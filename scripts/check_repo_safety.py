"""Git 管理対象に秘密情報やモデル本体が無いかを確認する。"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

# 追跡されていてはならない拡張子。大文字小文字は区別しない。
_BLOCKED_SUFFIXES = {
    ".safetensors",
    ".ckpt",
    ".pt",
    ".pth",
    ".bin",
    ".gguf",
    ".ggml",
    ".onnx",
    ".engine",
    ".plan",
    ".trt",
    ".tflite",
    ".h5",
    ".hdf5",
    ".npz",
    ".pkl",
    ".glb",
    ".fbx",
    ".blend",
}

# 秘密ファイルとして扱う拡張子。
_SECRET_SUFFIXES = {".pem", ".key", ".p12", ".pfx"}

# Git に置くべきでない大きさ。2MB のモデル見逃しを防ぐ。
_MAX_TRACKED_BYTES = 1_000_000

# 識別子の hf_ ではなく、実トークンらしい連続だけを見る。
_TOKEN_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"BEGIN (?:RSA )?PRIVATE KEY"),
)

# 検査スクリプト自身の正規表現は秘密値ではない。
_SKIP_CONTENT = {"scripts/check_repo_safety.py"}


def tracked_files(root: Path) -> list[str]:
    """git ls-files の結果を返す。"""
    completed = subprocess.run(
        ["git", "ls-files"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def inspect_files(root: Path, files: list[str]) -> list[str]:
    """指定ファイル一覧を検査し、問題メッセージを返す。"""
    problems: list[str] = []
    for relative in files:
        path = Path(relative)
        name = path.name.lower()
        suffix = path.suffix.lower()
        # .env.example 以外の .env* は追跡禁止。
        if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
            problems.append(f"secret file tracked: {relative}")
        # 大文字拡張子の鍵ファイルも見逃さない。
        if suffix in _SECRET_SUFFIXES:
            problems.append(f"secret file tracked: {relative}")
        # モデル本体の拡張子は追跡禁止。
        if suffix in _BLOCKED_SUFFIXES:
            problems.append(f"model binary tracked: {relative}")

        full_path = root / relative
        if not full_path.is_file():
            continue
        size = full_path.stat().st_size
        # サイズ上限を超える追跡ファイルはモデル混入の疑いとして止める。
        if size > _MAX_TRACKED_BYTES:
            problems.append(f"large file tracked: {relative}")
        # バイナリや巨大ファイルは内容検査しない。
        if suffix in _BLOCKED_SUFFIXES or size > _MAX_TRACKED_BYTES:
            continue
        if relative.replace("\\", "/") in _SKIP_CONTENT:
            continue
        try:
            text = full_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        # 1 ファイル内のトークンは先頭だけでなく全件見る。
        for pattern in _TOKEN_PATTERNS:
            if pattern.search(text):
                problems.append(f"possible secret marker in {relative}")
                break
    return problems


def main() -> int:
    """問題があれば終了コード 1 を返す。"""
    root = Path(__file__).resolve().parents[1]
    problems = inspect_files(root, tracked_files(root))
    if problems:
        for item in problems:
            print(item)
        return 1
    print("repo safety check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
