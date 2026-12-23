"""Blender プロジェクト、起動、再取り込み。"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from modelforge.blender.discover import discover_blender
from modelforge.blender.launcher import run_blender_script
from modelforge.config import AppConfig
from modelforge.db.store import Database, new_id, utc_now
from modelforge.errors import BlenderError
from modelforge.storage import resolve_user_path, safe_storage_id, validate_mesh_file
from modelforge.threed.artifacts import ArtifactStore
from modelforge.threed.meshutil import inspect_mesh


class BlenderService:
    """Blend を正本、FBX / GLB を派生成果物として扱う。"""

    def __init__(
        self,
        config: AppConfig,
        db: Database,
        artifacts: ArtifactStore,
    ) -> None:
        self.config = config
        self.db = db
        self.artifacts = artifacts

    def _saved_executable(self) -> str | None:
        env_path = os.environ.get("MODELFORGE_BLENDER_PATH", "").strip()
        # GUI で保存した環境変数を、起動時設定より優先する。
        if env_path:
            return env_path
        saved = self.config.storage.runtime / "blender_path.txt"
        if saved.is_file():
            text = saved.read_text(encoding="utf-8").strip()
            return text or None
        return self.config.threed.blender_executable

    def status(self) -> dict[str, Any]:
        return discover_blender(self._saved_executable())

    def set_executable(self, executable: str) -> dict[str, Any]:
        path = Path(executable)
        if not path.is_file():
            raise BlenderError(f"Blender 実行ファイルが見つかりません: {executable}")
        saved = self.config.storage.runtime / "blender_path.txt"
        saved.write_text(str(path.resolve()), encoding="utf-8")
        return discover_blender(str(path))

    def _project_dir(self, character_id: str | None, project_id: str) -> Path:
        if character_id:
            return self.config.storage.characters / character_id / "3d" / "blender"
        return self.config.storage.generated / "threed" / project_id / "blender"

    def open_artifact(
        self,
        artifact_id: str,
        gui: bool = True,
    ) -> dict[str, Any]:
        """作業コピーを作り、Blender で開く。原本は触らない。"""
        status = self.status()
        if not status.get("available"):
            raise BlenderError(str(status.get("detail")))
        artifact = self.artifacts.get(artifact_id)
        source = Path(artifact["file_path"])
        validate_mesh_file(source)
        project_id = new_id("blend")
        work = self._project_dir(artifact.get("character_id"), project_id)
        export_dir = work / "exports"
        project_dir = work / "project"
        backup_dir = work / "backups"
        for path in (export_dir, project_dir, backup_dir):
            path.mkdir(parents=True, exist_ok=True)
        staged = export_dir / source.name
        if source.resolve() != staged.resolve():
            shutil.copy2(source, staged)
        blend_path = project_dir / f"{project_id}.blend"
        script = Path(__file__).resolve().parent / "scripts" / "open_model.py"
        result = run_blender_script(
            status["executable"],
            script,
            {
                "job_id": project_id,
                "source": str(staged),
                "blend_path": str(blend_path),
            },
            gui=gui,
        )
        now = utc_now()
        self.db.execute(
            """
            INSERT INTO blender_projects (
                project_id, character_id, blend_path, source_artifact_id,
                version, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                artifact.get("character_id"),
                str(blend_path),
                artifact_id,
                1,
                now,
                now,
            ),
        )
        return {
            "project_id": project_id,
            "blend_path": str(blend_path),
            "source_artifact_id": artifact_id,
            "launch": result,
        }

    def backup_project(self, project_id: str) -> dict[str, Any]:
        project = self.get_project(project_id)
        blend_path = Path(project["blend_path"])
        if not blend_path.is_file():
            raise BlenderError("Blend ファイルがまだ保存されていません。")
        backup_dir = blend_path.parent.parent / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        dest = backup_dir / f"{blend_path.stem}_{utc_now().replace(':', '')}.blend"
        shutil.copy2(blend_path, dest)
        return {"project_id": project_id, "backup_path": str(dest)}

    def get_project(self, project_id: str) -> dict[str, Any]:
        row = self.db.query_one(
            "SELECT * FROM blender_projects WHERE project_id = ?",
            (project_id,),
        )
        if row is None:
            raise BlenderError(f"Blender プロジェクトが見つかりません: {project_id}")
        return row

    def list_projects(self, character_id: str | None = None) -> list[dict[str, Any]]:
        if character_id:
            return self.db.query(
                "SELECT * FROM blender_projects WHERE character_id = ? ORDER BY created_at",
                (character_id,),
            )
        return self.db.query("SELECT * FROM blender_projects ORDER BY created_at")

    def reimport(
        self,
        file_path: str,
        character_id: str | None,
        source_artifact_id: str | None,
        generation_job_id: str | None = None,
    ) -> dict[str, Any]:
        """編集結果を新しい Artifact として登録する。原本は残す。"""
        path = resolve_user_path(file_path, self.config)
        validate_mesh_file(path)
        character_id = safe_storage_id(character_id, "character_id")
        stats = inspect_mesh(path)
        warnings = list(stats.get("warnings") or [])
        if not stats.get("has_mesh"):
            raise BlenderError("再取り込みするファイルにメッシュがありません。")
        artifact_type = path.suffix.lower().lstrip(".")
        version = self.artifacts.next_version(character_id, artifact_type)
        if character_id:
            dest_dir = (
                self.config.storage.characters
                / character_id
                / "3d"
                / "reimport"
                / artifact_type
                / f"v{version:03d}"
            )
        else:
            dest_dir = (
                self.config.storage.generated
                / "threed"
                / "reimport"
                / artifact_type
                / f"v{version:03d}"
            )
        dest_dir.mkdir(parents=True, exist_ok=False)
        dest = dest_dir / path.name
        try:
            # 編集結果は形式別・版専用ディレクトリへ複製し、元ファイルは残す。
            shutil.copy2(path, dest)
            copied = inspect_mesh(dest)
            if not copied.get("has_mesh"):
                raise BlenderError("複製後のメッシュを確認できませんでした。")
            artifact = self.artifacts.register(
                file_path=dest,
                artifact_type=artifact_type,
                character_id=character_id,
                generation_job_id=generation_job_id,
                source_artifact_id=source_artifact_id,
                metadata={
                    "origin": "blender_reimport",
                    "stats": copied,
                    "warnings": warnings,
                    "source_path": str(path),
                },
                version=version,
            )
        except Exception:
            # 失敗した複製は残さず、同じ版の再試行を可能にする。
            if dest_dir.exists():
                shutil.rmtree(dest_dir, ignore_errors=True)
            raise
        comparison = None
        if source_artifact_id:
            comparison = self.artifacts.compare(source_artifact_id, artifact["artifact_id"])
        return {
            "artifact": artifact,
            "stats": copied,
            "warnings": warnings,
            "comparison": comparison,
        }
