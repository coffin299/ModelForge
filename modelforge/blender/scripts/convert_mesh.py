"""Blender 内でメッシュ形式を変換する。原本は上書きしない。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy


def _payload() -> dict:
    """コマンドライン末尾の JSON パスを読む。"""
    if "--" not in sys.argv:
        raise RuntimeError("payload path is required")
    payload_path = Path(sys.argv[sys.argv.index("--") + 1])
    return json.loads(payload_path.read_text(encoding="utf-8"))


def _import_mesh(path: Path) -> None:
    """拡張子に応じて読み込む。"""
    suffix = path.suffix.lower()
    if suffix == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
        return
    if suffix in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(path))
        return
    if suffix == ".obj":
        bpy.ops.wm.obj_import(filepath=str(path))
        return
    raise RuntimeError(f"unsupported import: {suffix}")


def main() -> None:
    """読み込み後に指定形式へ書き出す。"""
    payload = _payload()
    source = Path(payload["source"])
    dest = Path(payload["dest"])
    export_format = str(payload["format"])
    settings = payload.get("settings") or {}
    dest.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _import_mesh(source)
    if export_format == "fbx":
        bpy.ops.export_scene.fbx(
            filepath=str(dest),
            use_selection=bool(settings.get("selected_only")),
            apply_scale_options="FBX_SCALE_ALL" if settings.get("apply_unit") else "FBX_SCALE_NONE",
            axis_forward=str(settings.get("forward_axis") or "-Z"),
            axis_up=str(settings.get("up_axis") or "Y"),
            bake_space_transform=bool(settings.get("apply_transform")),
            embed_textures=bool(settings.get("embed_textures")),
            path_mode="COPY" if settings.get("embed_textures") else "AUTO",
            use_mesh_modifiers=True,
            add_leaf_bones=False,
            bake_anim=bool(settings.get("export_animation")),
        )
        return
    if export_format in {"glb", "gltf"}:
        bpy.ops.export_scene.gltf(
            filepath=str(dest),
            export_format="GLB" if export_format == "glb" else "GLTF_SEPARATE",
            use_selection=bool(settings.get("selected_only")),
            export_materials="EXPORT" if settings.get("export_materials") else "NONE",
        )
        return
    raise RuntimeError(f"unsupported export: {export_format}")


if __name__ == "__main__":
    main()
