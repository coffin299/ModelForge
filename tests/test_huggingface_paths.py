"""Hugging Face 保存先計算のテスト。"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

from modelforge.download.huggingface import format_hf_download_error, local_dir_for


class HuggingFacePathTests(unittest.TestCase):
    """サブフォルダ付き filename でも保存先がずれないことを確認する。"""

    def setUp(self) -> None:
        # テスト間で実トークンが混ざらないよう、開始前の値を退避する。
        self._previous_hf = os.environ.get("HF_TOKEN")
        self._previous_hub = os.environ.get("HUGGINGFACE_HUB_TOKEN")
        os.environ.pop("HF_TOKEN", None)
        os.environ.pop("HUGGINGFACE_HUB_TOKEN", None)

    def tearDown(self) -> None:
        # 退避した環境変数を戻し、他テストへ影響させない。
        if self._previous_hf is None:
            os.environ.pop("HF_TOKEN", None)
        else:
            os.environ["HF_TOKEN"] = self._previous_hf
        if self._previous_hub is None:
            os.environ.pop("HUGGINGFACE_HUB_TOKEN", None)
        else:
            os.environ["HUGGINGFACE_HUB_TOKEN"] = self._previous_hub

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

    def test_gated_error_with_token_asks_for_repo_access(self) -> None:
        # トークン設定済みの 403 は、再入力ではなくアクセス権不足として案内する。
        os.environ["HF_TOKEN"] = "hf_test_token_value"
        message = format_hf_download_error(
            "stabilityai/stable-fast-3d",
            "config.yaml",
            RuntimeError(
                "403 Client Error. Cannot access gated repo. "
                "Access to model stabilityai/stable-fast-3d is restricted and "
                "you are not in the authorized list. Visit "
                "https://huggingface.co/stabilityai/stable-fast-3d to ask for access."
            ),
            gated=True,
            authentication_required=True,
        )
        self.assertIn("HF_TOKEN は設定済み", message)
        self.assertIn("アクセス権がありません", message)
        self.assertIn("https://huggingface.co/stabilityai/stable-fast-3d", message)
        self.assertNotIn("HF_TOKEN または HUGGINGFACE_HUB_TOKEN を設定してください", message)
        self.assertNotIn("hf_test_token_value", message)


if __name__ == "__main__":
    unittest.main()
