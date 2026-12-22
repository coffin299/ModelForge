"""Blender でメッシュ統計を出す。形状の完全比較はしない。"""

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


def main() -> None:
    """読み込んだシーンの統計を JSON で出す。"""
    payload = _payload()
    source = Path(payload["source"])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    suffix = source.suffix.lower()
    if suffix == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(source))
    elif suffix in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(source))
    elif suffix == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(source))
    else:
        raise RuntimeError(f"unsupported source: {suffix}")
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    vertex_count = sum(len(obj.data.vertices) for obj in meshes)
    face_count = sum(len(obj.data.polygons) for obj in meshes)
    report = {
        "has_mesh": bool(meshes),
        "object_count": len(bpy.context.scene.objects),
        "mesh_count": len(meshes),
        "vertex_count": vertex_count,
        "face_count": face_count,
        "material_count": len(bpy.data.materials),
        "texture_count": len(bpy.data.images),
    }
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
