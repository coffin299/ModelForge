"""設定読込と保存先変換のテスト。"""

from __future__ import annotations

import unittest
from pathlib import Path

from modelforge.config import load_config, remap_destination
from modelforge.errors import ConfigError

_ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    """既定設定が読めることを確認する。"""

    def test_load_default_config(self) -> None:
        """default.yaml と registry パスが解決できる。"""
        config = load_config(_ROOT)
        self.assertTrue(config.registry_path.is_file())
        self.assertEqual(config.storage.models, (_ROOT / "models").resolve())
        # エンハンス用 System Prompt は Character Sheet Planner の v2。
        self.assertEqual(
            config.image.system_prompt_path,
            (_ROOT / "configs" / "prompts" / "enhance_v2.txt").resolve(),
        )
        # 低 VRAM 向けに、使用後 eject が既定で有効。
        self.assertTrue(config.image.eject_after_use)
        # 実測できる環境では、極端に少ない空き VRAM で開始しない。
        self.assertEqual(config.image.required_free_mb, 256)
        self.assertEqual(config.image.llm_required_free_mb, 256)

    def test_remap_models_prefix(self) -> None:
        """models/ 接頭辞がモデル保存先へ写る。"""
        config = load_config(_ROOT)
        mapped = remap_destination(
            "models/hunyuan3d-2mv/model.safetensors",
            config,
        )
        expected = (
            _ROOT / "models" / "hunyuan3d-2mv" / "model.safetensors"
        ).resolve()
        self.assertEqual(mapped, expected)

    def test_remap_rejects_traversal(self) -> None:
        """models/../../ でモデル保存先の外へ出られない。"""
        config = load_config(_ROOT)
        with self.assertRaises(ConfigError):
            remap_destination("models/../../tmp/evil.bin", config)
        with self.assertRaises(ConfigError):
            remap_destination("/etc/cron.d/x", config)


if __name__ == "__main__":
    unittest.main()
