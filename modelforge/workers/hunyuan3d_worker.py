"""Hunyuan3D-2mv 独立 Worker。本体環境へ依存を入れない。"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def _prepare_path() -> None:
    """公式リポジトリが指定されていれば import パスへ足す。"""
    root = os.environ.get("MODELFORGE_HUNYUAN3D_ROOT", "").strip()
    if root:
        sys.path.insert(0, root)


def main(argv: list[str] | None = None) -> int:
    """status または generate を処理する。"""
    args = argv if argv is not None else sys.argv[1:]
    command = args[0] if args else "status"
    _prepare_path()
    try:
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline  # noqa: F401
    except ImportError:
        print("hy3dgen is not installed in this worker environment", file=sys.stderr)
        return 2
    if command == "status":
        print("available")
        return 0
    if command != "generate":
        print(f"unknown command: {command}", file=sys.stderr)
        return 1
    payload = json.loads(sys.stdin.read() or "{}")
    return _generate(payload)


def _release_cuda() -> None:
    """Worker 終了前に CUDA キャッシュを解放する。"""
    try:
        import torch
    except ImportError:
        # torch が無い環境では何もしない。
        return
    # GPU が使える場合だけキャッシュを空ける。
    if torch.cuda.is_available():
        # 未使用キャッシュをドライバへ返す。
        torch.cuda.empty_cache()
        # IPC 経由の残りも落とす。
        torch.cuda.ipc_collect()


def _generate(payload: dict) -> int:
    """公式の辞書入力で形状を生成し、GLB を書く。"""
    import torch
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    from PIL import Image

    pipeline = None
    mesh = None
    try:
        views = {}
        for key, path_value in (payload.get("views") or {}).items():
            image = Image.open(path_value).convert("RGBA")
            views[key] = image
        if not views:
            print("no multiview images", file=sys.stderr)
            return 3
        model_dir = Path(payload.get("model_dir") or "")
        local_sub = model_dir / "hunyuan3d-dit-v2-mv"
        if local_sub.is_dir():
            pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                str(model_dir),
                subfolder="hunyuan3d-dit-v2-mv",
                use_safetensors=True,
            )
        else:
            pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                "tencent/Hunyuan3D-2mv",
                subfolder="hunyuan3d-dit-v2-mv",
                use_safetensors=True,
            )
        params = payload.get("params") or {}
        seed = int(params.get("seed", 12345))
        mesh = pipeline(
            image=views,
            num_inference_steps=int(params.get("num_inference_steps", 30)),
            octree_resolution=int(params.get("octree_resolution", 380)),
            num_chunks=int(params.get("num_chunks", 20000)),
            generator=torch.manual_seed(seed),
            output_type="trimesh",
        )[0]
        output_dir = Path(payload["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        mesh_path = output_dir / "original_mesh.glb"
        mesh.export(str(mesh_path))
        print(
            json.dumps(
                {
                    "status": "completed",
                    "mesh_path": str(mesh_path),
                    "preview_path": str(mesh_path),
                    "textures": [],
                    "warnings": [
                        "Hunyuan3D-2mv は形状生成です。テクスチャは別モデルが必要です。"
                    ],
                },
                ensure_ascii=False,
            )
        )
        return 0
    finally:
        # 参照を切り、次モデルのために VRAM を空ける。
        del mesh
        del pipeline
        _release_cuda()


if __name__ == "__main__":
    raise SystemExit(main())
