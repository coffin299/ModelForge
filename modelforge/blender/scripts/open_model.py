"""FBX を読み込み、編集可能な Blend を保存する。原本は変更しない。"""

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
    """シーンを初期化し、対象メッシュを読み込む。"""
    payload = _payload()
    source = Path(payload["source"])
    blend_path = Path(payload["blend_path"])
    blend_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    suffix = source.suffix.lower()
    if suffix == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(source))
    elif suffix in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(source))
    else:
        raise RuntimeError(f"unsupported source: {suffix}")
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError("imported scene has no mesh")
    for index, obj in enumerate(meshes, start=1):
        if not obj.name or obj.name.startswith("Cube"):
            obj.name = f"ModelForgeMesh_{index:03d}"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))


if __name__ == "__main__":
    main()
