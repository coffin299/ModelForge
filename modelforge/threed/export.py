"""FBX / GLB のパッケージ出力。無いテクスチャは作らない。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from modelforge.blender.discover import discover_blender
from modelforge.blender.launcher import run_blender_script
from modelforge.config import AppConfig
from modelforge.errors import ThreeDError
from modelforge.threed.meshutil import inspect_mesh, resolve_gltf_uri

# Export で受け付ける形式。
ALLOWED_EXPORT_FORMATS = {"fbx", "glb", "gltf", "obj"}

# Blender で扱いやすい初期値。軸変換は一度だけ適用する。
DEFAULT_EXPORT_SETTINGS = {
    "apply_transform": True,
    "forward_axis": "-Z",
    "up_axis": "Y",
    "apply_unit": True,
    "embed_textures": False,
    "selected_only": False,
    "export_materials": True,
    "export_animation": False,
}


class MeshExporter:
    """存在するメッシュとテクスチャだけをパッケージする。"""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def export_package(
        self,
        source_path: Path,
        output_dir: Path,
        export_format: str,
        settings: dict[str, Any] | None = None,
        texture_paths: list[Path] | None = None,
    ) -> dict[str, Any]:
        """指定形式で出力し、実在テクスチャだけ同梱する。"""
        if not source_path.is_file():
            raise ThreeDError(f"Export 元がありません: {source_path}")
        merged = dict(DEFAULT_EXPORT_SETTINGS)
        if settings:
            merged.update(settings)
        suffix = export_format.lower().lstrip(".")
        # パスに使える形式名だけを許可する。
        if suffix not in ALLOWED_EXPORT_FORMATS:
            raise ThreeDError(f"未対応の Export 形式です: {export_format}")
        created_dir = False
        if output_dir.exists() and any(output_dir.iterdir()):
            raise ThreeDError(f"Export 先が既に存在します: {output_dir}")
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            created_dir = True
            textures_dir = output_dir / "textures"
            packed = self._pack_textures(texture_paths or [], textures_dir)
            dest = output_dir / f"{output_dir.name}.{suffix}"
            if dest.exists():
                raise ThreeDError(f"Export 先ファイルが既に存在します: {dest}")
            if source_path.suffix.lower() == f".{suffix}":
                if source_path.resolve() != dest.resolve():
                    self._copy_mesh(source_path, dest)
            else:
                self._convert(source_path, dest, suffix, merged)
            stats = inspect_mesh(dest)
            # 宣言と実体が食い違う結果は、Blender があっても成功扱いにしない。
            if _mesh_stats_untrusted(stats):
                raise ThreeDError("Export 結果のメッシュ実体が宣言と一致しません。")
            if not stats.get("has_mesh") or not stats.get("vertex_count"):
                stats = self._verify_with_blender(dest, stats)
            if not stats.get("has_mesh") or not stats.get("vertex_count"):
                raise ThreeDError("Export 結果に有効なメッシュがありません。")
            manifest = {
                "source": str(source_path),
                "output": str(dest),
                "format": suffix,
                "settings": merged,
                "textures": packed,
                "stats": stats,
            }
            manifest_path = output_dir / "manifest.json"
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self._verify_textures(dest, packed)
            return manifest
        except Exception:
            # 失敗した出力ディレクトリを残すと再試行できない。
            if created_dir and output_dir.exists():
                shutil.rmtree(output_dir, ignore_errors=True)
            raise

    def _copy_mesh(self, source_path: Path, dest: Path) -> None:
        """同形式コピー。glTF は外部 buffer / image も一緒に置く。"""
        shutil.copy2(source_path, dest)
        if source_path.suffix.lower() != ".gltf":
            return
        payload = json.loads(source_path.read_text(encoding="utf-8"))
        changed = False
        for key in ("buffers", "images"):
            for item in payload.get(key) or []:
                uri = str(item.get("uri") or "")
                if not uri or uri.startswith("data:"):
                    continue
                source_ref = resolve_gltf_uri(source_path.parent, uri)
                if not source_ref.is_file():
                    raise ThreeDError(f"glTF の外部参照がありません: {uri}")
                target_name = Path(uri).name
                target = dest.parent / target_name
                if source_ref != target.resolve():
                    shutil.copy2(source_ref, target)
                # 出力先では同じフォルダのファイル名だけを参照する。
                if item.get("uri") != target_name:
                    item["uri"] = target_name
                    changed = True
        if changed:
            dest.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def _pack_textures(
        self,
        texture_paths: list[Path],
        textures_dir: Path,
    ) -> list[dict[str, str]]:
        packed = []
        for path in texture_paths:
            if not path.is_file():
                continue
            textures_dir.mkdir(parents=True, exist_ok=True)
            dest = textures_dir / path.name
            if path.resolve() != dest.resolve():
                shutil.copy2(path, dest)
            packed.append({"name": path.name, "path": str(dest)})
        return packed

    def _convert(
        self,
        source_path: Path,
        dest: Path,
        suffix: str,
        settings: dict[str, Any],
    ) -> None:
        blender = discover_blender(self.config.threed.blender_executable)
        if not blender.get("available"):
            raise ThreeDError(
                "形式変換には Blender が必要です。未導入のため Export できません。"
            )
        script = (
            Path(__file__).resolve().parents[1]
            / "blender"
            / "scripts"
            / "convert_mesh.py"
        )
        result = run_blender_script(
            blender["executable"],
            script,
            {
                "source": str(source_path),
                "dest": str(dest),
                "format": suffix,
                "settings": settings,
            },
        )
        if not dest.is_file():
            raise ThreeDError(
                "Blender 変換に失敗しました: " + str(result.get("detail") or "")
            )

    def _verify_with_blender(
        self,
        mesh_path: Path,
        stats: dict[str, Any],
    ) -> dict[str, Any]:
        """FBX / Blend など自前検査が足りない形式を Blender で確認する。"""
        blender = discover_blender(self.config.threed.blender_executable)
        if not blender.get("available"):
            stats.setdefault("warnings", []).append(
                "Blender が無いためメッシュを検証できません。"
            )
            return stats
        script = (
            Path(__file__).resolve().parents[1]
            / "blender"
            / "scripts"
            / "validate_mesh.py"
        )
        result = run_blender_script(
            blender["executable"],
            script,
            {"source": str(mesh_path)},
        )
        report = result.get("json")
        # Blender スクリプトは stdout 最終行へ JSON を出す。
        if report is None:
            detail = str(result.get("detail") or "")
            for line in reversed(detail.splitlines()):
                text = line.strip()
                if text.startswith("{") and text.endswith("}"):
                    report = json.loads(text)
                    break
        if isinstance(report, dict) and report.get("has_mesh"):
            merged = dict(stats)
            merged.update(
                {
                    "has_mesh": True,
                    "vertex_count": report.get("vertex_count"),
                    "face_count": report.get("face_count"),
                    "object_count": report.get("object_count"),
                }
            )
            return merged
        return stats

    def _verify_textures(self, mesh_path: Path, packed: list[dict[str, str]]) -> None:
        """同梱したテクスチャが実在することだけ確認する。"""
        for item in packed:
            if not Path(item["path"]).is_file():
                raise ThreeDError(f"同梱テクスチャが見つかりません: {item['name']}")
        if mesh_path.suffix.lower() == ".fbx":
            text = mesh_path.read_bytes()[:64]
            if not text:
                raise ThreeDError("Export した FBX が空です。")


def _mesh_stats_untrusted(stats: dict[str, Any]) -> bool:
    """宣言と実体の不一致警告があるかを返す。"""
    markers = (
        "一致しません",
        "不正です",
        "許可範囲外",
    )
    for item in stats.get("warnings") or []:
        # 申告値を信用できない警告があれば、後段の Blender 確認へ進まない。
        if any(marker in str(item) for marker in markers):
            return True
    return False
