"""3D Artifact の登録とバージョン管理。原本は上書きしない。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from modelforge.db.store import Database, new_id, utc_now
from modelforge.errors import ThreeDError
from modelforge.threed.meshutil import compare_stats, inspect_mesh


class ArtifactStore:
    """生成物と編集物を別バージョンとして保存する。"""

    def __init__(self, db: Database) -> None:
        self.db = db

    def next_version(self, character_id: str | None, artifact_type: str) -> int:
        """同じキャラクターと種別の次バージョンを返す。"""
        if character_id:
            row = self.db.query_one(
                """
                SELECT MAX(version) AS version
                FROM threed_artifacts
                WHERE character_id = ? AND artifact_type = ?
                """,
                (character_id, artifact_type),
            )
        else:
            row = self.db.query_one(
                """
                SELECT MAX(version) AS version
                FROM threed_artifacts
                WHERE character_id IS NULL AND artifact_type = ?
                """,
                (artifact_type,),
            )
        current = int((row or {}).get("version") or 0)
        return current + 1

    def register(
        self,
        *,
        file_path: Path,
        artifact_type: str,
        character_id: str | None,
        generation_job_id: str | None,
        source_artifact_id: str | None,
        metadata: dict[str, Any],
        version: int | None = None,
    ) -> dict[str, Any]:
        """新しい Artifact を登録する。既存ファイルは消さない。"""
        if not file_path.is_file():
            raise ThreeDError(f"Artifact ファイルがありません: {file_path}")
        if character_id:
            row = self.db.query_one(
                "SELECT character_id FROM characters WHERE character_id = ?",
                (character_id,),
            )
            if row is None:
                raise ThreeDError(f"キャラクターが見つかりません: {character_id}")
        if source_artifact_id:
            parent = self.db.query_one(
                "SELECT artifact_id FROM threed_artifacts WHERE artifact_id = ?",
                (source_artifact_id,),
            )
            if parent is None:
                raise ThreeDError(f"親 Artifact が見つかりません: {source_artifact_id}")
        artifact_id = new_id("art")
        resolved_version = version or self.next_version(character_id, artifact_type)
        now = utc_now()
        self.db.execute(
            """
            INSERT INTO threed_artifacts (
                artifact_id, character_id, generation_job_id, artifact_type,
                file_path, source_artifact_id, version, metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                artifact_id,
                character_id,
                generation_job_id,
                artifact_type,
                str(file_path),
                source_artifact_id,
                resolved_version,
                json.dumps(metadata, ensure_ascii=False),
                now,
            ),
        )
        return self.get(artifact_id)

    def get(self, artifact_id: str) -> dict[str, Any]:
        row = self.db.query_one(
            "SELECT * FROM threed_artifacts WHERE artifact_id = ?",
            (artifact_id,),
        )
        if row is None:
            raise ThreeDError(f"Artifact が見つかりません: {artifact_id}")
        row["metadata"] = json.loads(row.pop("metadata_json"))
        return row

    def list_for_character(self, character_id: str) -> list[dict[str, Any]]:
        rows = self.db.query(
            """
            SELECT * FROM threed_artifacts
            WHERE character_id = ?
            ORDER BY created_at
            """,
            (character_id,),
        )
        for row in rows:
            row["metadata"] = json.loads(row.pop("metadata_json"))
        return rows

    def list_all(self) -> list[dict[str, Any]]:
        rows = self.db.query("SELECT * FROM threed_artifacts ORDER BY created_at")
        for row in rows:
            row["metadata"] = json.loads(row.pop("metadata_json"))
        return rows

    def stats(self, artifact_id: str) -> dict[str, Any]:
        artifact = self.get(artifact_id)
        path = Path(artifact["file_path"])
        if path.suffix.lower() in {".glb", ".gltf", ".fbx", ".obj", ".blend"}:
            return inspect_mesh(path)
        return {
            "file_path": str(path),
            "file_size": path.stat().st_size if path.is_file() else 0,
            "format": path.suffix.lstrip("."),
        }

    def compare(self, left_id: str, right_id: str) -> dict[str, Any]:
        return compare_stats(self.stats(left_id), self.stats(right_id))
