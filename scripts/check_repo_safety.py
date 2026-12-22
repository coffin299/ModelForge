"""Git 管理対象に秘密情報やモデル本体が無いかを確認する。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# 追跡されていてはならない拡張子。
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
}

# 値は出さず、それらしい代入や鍵ヘッダだけを見る。
_SECRET_MARKERS = (
    "BEGIN PRIVATE KEY",
    "BEGIN RSA PRIVATE KEY",
    "hf_",
    "ghp_",
    "sk-",
)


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


def main() -> int:
    """問題があれば終了コード 1 を返す。"""
    root = Path(__file__).resolve().parents[1]
    problems: list[str] = []
    files = tracked_files(root)

    for relative in files:
        path = Path(relative)
        # 秘密ファイル名は追跡禁止。
        if path.name == ".env" or path.suffix in {".pem", ".key", ".p12", ".pfx"}:
            problems.append(f"secret file tracked: {relative}")
        # モデル本体の拡張子は追跡禁止。
        if path.suffix.lower() in _BLOCKED_SUFFIXES:
            problems.append(f"model binary tracked: {relative}")

        full_path = root / relative
        # バイナリは内容検査しない。
        if not full_path.is_file() or full_path.suffix.lower() in _BLOCKED_SUFFIXES:
            continue
        try:
            text = full_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for marker in _SECRET_MARKERS:
            # サンプルの空トークン説明は許可し、実値らしい長い一致だけ見る。
            if marker in text and relative not in {".env.example", "scripts/check_repo_safety.py"}:
                if marker in {"hf_", "ghp_", "sk-"}:
                    # 接頭辞の直後に十分な長さがある場合だけ疑う。
                    index = text.find(marker)
                    snippet = text[index:index + 24]
                    if len(snippet) >= 20 and "example" not in snippet.lower():
                        problems.append(f"possible secret marker in {relative}")
                        break
                else:
                    problems.append(f"possible secret marker in {relative}")
                    break

    if problems:
        for item in problems:
            print(item)
        return 1
    print("repo safety check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
