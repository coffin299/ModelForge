"""Hugging Face 保存先計算のテスト。"""

from __future__ import annotations

import unittest
from pathlib import Path

from modelforge.download.huggingface import local_dir_for


class HuggingFacePathTests(unittest.TestCase):
    """サブフォルダ付き filename でも保存先がずれないことを確認する。"""

    def test_local_dir_for_nested_filename(self) -> None:
        destination = Path("models/hunyuan3d-2mv/hunyuan3d-dit-v2-mv/config.yaml")
        local_dir = local_dir_for(
            destination,
            "hunyuan3d-dit-v2-mv/config.yaml",
        )
        self.assertEqual(local_dir, Path("models/hunyuan3d-2mv"))


if __name__ == "__main__":
    unittest.main()
