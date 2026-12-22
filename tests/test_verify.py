"""ファイル検証のテスト。"""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from modelforge.download.verify import verify_file
from modelforge.errors import VerificationError
from modelforge.registry import ModelFile


class VerifyTests(unittest.TestCase):
    """サイズとハッシュの一致判定を確認する。"""

    def test_matching_hash_passes(self) -> None:
        """正しいサイズとハッシュなら成功する。"""
        payload = b"modelforge-fixture"
        digest = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.bin"
            path.write_bytes(payload)
            spec = ModelFile(
                filename="sample.bin",
                destination="models/sample.bin",
                size_bytes=len(payload),
                sha256=digest,
            )
            verify_file(path, spec)

    def test_hash_mismatch_fails(self) -> None:
        """ハッシュ不一致は失敗する。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.bin"
            path.write_bytes(b"abc")
            spec = ModelFile(
                filename="sample.bin",
                destination="models/sample.bin",
                size_bytes=3,
                sha256="0" * 64,
            )
            with self.assertRaises(VerificationError):
                verify_file(path, spec)


if __name__ == "__main__":
    unittest.main()
