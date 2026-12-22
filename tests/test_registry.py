"""レジストリ読込のテスト。"""

from __future__ import annotations

import unittest
from pathlib import Path

from modelforge.registry import get_model, load_registry

# リポジトリルートの実レジストリを使う。
_ROOT = Path(__file__).resolve().parents[1]
_REGISTRY = _ROOT / "configs" / "models" / "registry.yaml"


class RegistryTests(unittest.TestCase):
    """仮登録モデルが読めることを確認する。"""

    def test_load_placeholder_model(self) -> None:
        """Hunyuan3D-2mv の仮登録が読める。"""
        models = load_registry(_REGISTRY)
        model = get_model(models, "hunyuan3d-2mv")
        self.assertEqual(model.source["repository"], "tencent/Hunyuan3D-2mv")
        self.assertFalse(model.enabled)
        self.assertEqual(model.license.identifier, "tencent-hunyuan-community")
        self.assertEqual(len(model.files), 2)

    def test_unknown_model_raises(self) -> None:
        """未登録 ID はエラーになる。"""
        models = load_registry(_REGISTRY)
        with self.assertRaises(Exception):
            get_model(models, "missing-model")


if __name__ == "__main__":
    unittest.main()
