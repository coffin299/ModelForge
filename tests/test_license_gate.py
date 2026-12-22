"""ライセンスゲートのテスト。"""

from __future__ import annotations

import unittest
from pathlib import Path

from modelforge.errors import LicenseGateError
from modelforge.license_gate import DownloadConsent, ensure_download_allowed
from modelforge.registry import get_model, load_registry

_ROOT = Path(__file__).resolve().parents[1]
_REGISTRY = _ROOT / "configs" / "models" / "registry.yaml"


class LicenseGateTests(unittest.TestCase):
    """仮登録モデルが自動取得されないことを確認する。"""

    def setUp(self) -> None:
        models = load_registry(_REGISTRY)
        self.model = get_model(models, "hunyuan3d-2mv")

    def test_disabled_model_is_blocked(self) -> None:
        """enabled: false なら拒否する。"""
        with self.assertRaises(LicenseGateError):
            ensure_download_allowed(self.model, DownloadConsent())

    def test_license_flag_required(self) -> None:
        """無効解除だけではライセンス確認不足で拒否する。"""
        with self.assertRaises(LicenseGateError):
            ensure_download_allowed(
                self.model,
                DownloadConsent(allow_disabled=True),
            )

    def test_explicit_flags_allow_download(self) -> None:
        """両方の明示フラグがあれば通過する。"""
        ensure_download_allowed(
            self.model,
            DownloadConsent(accept_license=True, allow_disabled=True),
        )


if __name__ == "__main__":
    unittest.main()
