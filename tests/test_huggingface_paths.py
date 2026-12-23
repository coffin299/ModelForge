"""Hugging Face 保存先計算のテスト。"""

from __future__ import annotations

import unittest
from pathlib import Path

from modelforge.download.huggingface import format_hf_download_error, local_dir_for


class HuggingFacePathTests(unittest.TestCase):
    """サブフォルダ付き filename でも保存先がずれないことを確認する。"""

    def test_local_dir_for_nested_filename(self) -> None:
        destination = Path("models/hunyuan3d-2mv/hunyuan3d-dit-v2-mv/config.yaml")
        local_dir = local_dir_for(
            destination,
            "hunyuan3d-dit-v2-mv/config.yaml",
        )
        self.assertEqual(local_dir, Path("models/hunyuan3d-2mv"))

    def test_gated_error_asks_for_hf_token(self) -> None:
        message = format_hf_download_error(
            "stabilityai/stable-fast-3d",
            "config.yaml",
            RuntimeError("401 Client Error: gated repo"),
            gated=True,
            authentication_required=True,
        )
        self.assertIn("stabilityai/stable-fast-3d/config.yaml", message)
        self.assertIn("HF_TOKEN", message)
        self.assertIn("利用条件に同意", message)
        self.assertIn("401 Client Error: gated repo", message)


if __name__ == "__main__":
    unittest.main()
