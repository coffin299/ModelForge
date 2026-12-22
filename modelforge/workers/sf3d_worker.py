"""Stable Fast 3D 独立 Worker。本体環境へ依存を入れない。"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def _prepare_path() -> None:
    """公式リポジトリが指定されていれば import パスへ足す。"""
    root = os.environ.get("MODELFORGE_SF3D_ROOT", "").strip()
    if root:
        sys.path.insert(0, root)


def main(argv: list[str] | None = None) -> int:
    """status または generate を処理する。"""
    args = argv if argv is not None else sys.argv[1:]
    command = args[0] if args else "status"
    _prepare_path()
    try:
        import sf3d  # noqa: F401
    except ImportError:
        print("sf3d is not installed in this worker environment", file=sys.stderr)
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
    """単一画像から GLB を書く。公式 run.py があればそれを使う。"""
    root = os.environ.get("MODELFORGE_SF3D_ROOT", "").strip()
    run_py = Path(root) / "run.py" if root else None
    output_dir = Path(payload["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    if run_py is None or not run_py.is_file():
        print("MODELFORGE_SF3D_ROOT に run.py がありません。", file=sys.stderr)
        return 3
    import subprocess

    completed = subprocess.run(
        [
            sys.executable,
            str(run_py),
            str(payload["image_path"]),
            "--output-dir",
            str(output_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        print(completed.stderr or completed.stdout, file=sys.stderr)
        return completed.returncode
    glbs = list(output_dir.rglob("*.glb"))
    if not glbs:
        print("SF3D が GLB を出力しませんでした。", file=sys.stderr)
        return 4
    mesh_path = output_dir / "original_mesh.glb"
    if glbs[0].resolve() != mesh_path.resolve():
        mesh_path.write_bytes(glbs[0].read_bytes())
    # run.py 子プロセス終了後に、この Worker 側の CUDA キャッシュも空ける。
    _release_cuda()
    print(
        json.dumps(
            {
                "status": "completed",
                "mesh_path": str(mesh_path),
                "preview_path": str(mesh_path),
                "textures": [],
                "warnings": [],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
