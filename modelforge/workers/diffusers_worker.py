"""Diffusers 推論 Worker。torch / diffusers は Worker 環境にだけ必要。"""

from __future__ import annotations

import json
import sys


def main(argv: list[str] | None = None) -> int:
    """status または generate を処理する。"""
    args = argv if argv is not None else sys.argv[1:]
    command = args[0] if args else "status"
    try:
        import diffusers  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        print("diffusers worker dependencies are not installed", file=sys.stderr)
        return 2

    if command == "status":
        print("available")
        return 0
    if command == "generate":
        # 実推論は Worker 環境が整ってから実装を拡張する。現状は未実装を明示する。
        json.loads(sys.stdin.read() or "{}")
        print("diffusers generate is not implemented in this worker yet", file=sys.stderr)
        return 3
    if command == "unload":
        # 常駐しない Worker なので、キャッシュ解放だけ試みる。
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        print("unloaded")
        return 0
    print(f"unknown command: {command}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
