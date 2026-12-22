"""取得済みファイルのサイズと SHA256 検証。"""

from __future__ import annotations

import hashlib
from pathlib import Path

from modelforge.errors import VerificationError
from modelforge.registry import ModelFile

# 大きなファイルでもメモリを使い切らないよう分割して読む。
_CHUNK_SIZE = 1024 * 1024


def sha256_file(path: Path) -> str:
    """ファイル全体の SHA256 を 16 進文字列で返す。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        # 末尾までチャンク単位で更新する。
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, spec: ModelFile) -> None:
    """定義がある項目だけを検証する。不一致なら失敗させる。"""
    # ファイルが無ければ検証以前に失敗。
    if not path.is_file():
        raise VerificationError(f"検証対象ファイルがありません: {path}")

    actual_size = path.stat().st_size
    # 期待サイズがある場合だけ比較する。
    if spec.size_bytes is not None and actual_size != spec.size_bytes:
        raise VerificationError(
            f"サイズが一致しません: {path} "
            f"(actual={actual_size}, expected={spec.size_bytes})"
        )

    # ハッシュ未登録ならサイズ確認だけで通す。
    if not spec.sha256:
        return
    actual_hash = sha256_file(path)
    # 大文字小文字の差は無視して比較する。
    if actual_hash.lower() != spec.sha256.lower():
        raise VerificationError(f"SHA256 が一致しません: {path}")


def is_complete(path: Path, spec: ModelFile) -> bool:
    """既存ファイルが再利用可能なら True を返す。"""
    try:
        verify_file(path, spec)
    except VerificationError:
        # 検証失敗は未完了または破損として扱う。
        return False
    return True
