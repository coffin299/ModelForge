"""アプリ本体から mock を外したことと、旧設定との互換を確認する。"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from modelforge.config import load_config
from modelforge.db.store import Database
from modelforge.errors import GpuError, TrainingError
from modelforge.gpu.manager import GpuResourceManager, GpuSnapshot
from modelforge.gpu.residency import ModelResidencyController
from modelforge.image.router import ProviderRouter
from modelforge.lora.service import LoraService
from modelforge.storage import ensure_storage_dirs
from modelforge.threed.router import ThreeDProviderRouter
from modelforge.training.dataset import DatasetBuilder
from modelforge.training.manager import TrainingManager
from tests.samples import write_solid_png

_ROOT = Path(__file__).resolve().parents[1]


class MockRemovalTests(unittest.TestCase):
    """本体に mock が残っていないことと、旧設定の扱い。"""

    def test_app_has_no_mock_modules_or_choices(self) -> None:
        for module in (
            "modelforge.image.providers.mock",
            "modelforge.threed.providers.mock",
            "modelforge.prompt.providers.mock",
        ):
            self.assertIsNone(importlib.util.find_spec(module), module)
        # 画面の選択肢と文言にも残さない。
        for name in ("index.html", "app.js"):
            text = (_ROOT / "modelforge" / "web" / name).read_text(encoding="utf-8")
            self.assertNotIn("mock", text.lower(), name)
        config = load_config(_ROOT)
        self.assertNotIn("mock", ProviderRouter(config).list_provider_ids())
        self.assertNotIn("mock", ThreeDProviderRouter(config).list_provider_ids())

    def test_legacy_mock_env_falls_back_to_real_defaults(self) -> None:
        legacy = {
            "MODELFORGE_IMAGE_PROVIDER": "mock",
            "MODELFORGE_THREED_PROVIDER": "Mock",
        }
        with patch.dict(os.environ, legacy):
            config = load_config(_ROOT)
        self.assertEqual(config.image.default_provider, "diffusers")
        self.assertEqual(config.threed.default_provider, "hunyuan3d-2mv")

    def test_leftover_mock_entry_in_yaml_is_not_listed(self) -> None:
        config = load_config(_ROOT)
        path = _ROOT / "runtime" / f"providers_{uuid4().hex}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "providers:\n"
            "  - id: mock\n    type: mock\n"
            "  - id: diffusers\n    type: diffusers\n",
            encoding="utf-8",
        )
        self.addCleanup(path.unlink)
        config = replace(config, image=replace(config.image, providers_path=path))
        self.assertEqual(ProviderRouter(config).list_provider_ids(), ["diffusers"])

    def test_training_without_worker_fails_even_if_mock_is_requested(self) -> None:
        config = load_config(_ROOT)
        ensure_storage_dirs(config)
        db = Database(config.storage.runtime / f"mockless_{uuid4().hex}.sqlite3")
        image = config.storage.datasets / f"mockless_{uuid4().hex}.png"
        write_solid_png(image, 64, 64)
        dataset = DatasetBuilder(db, config).build([str(image)])
        manager = TrainingManager(
            db,
            config,
            GpuResourceManager(allow_unknown=True),
            LoraService(db, config),
        )
        with patch.dict(os.environ, {"MODELFORGE_LORA_TRAINER": ""}):
            with self.assertRaises(TrainingError):
                manager.start(dataset["dataset_id"], {"mock": True})

    def test_provider_named_mock_is_still_vram_checked(self) -> None:
        gpu = GpuResourceManager(allow_unknown=True)
        # 解放しても使用量が変わらない実 GPU を再現する。
        gpu.snapshot = lambda: GpuSnapshot(  # type: ignore[method-assign]
            True, "gpu", 8000, 4000, 4000, "nvidia-smi"
        )

        class Unchanged:
            async def unload_model(self) -> dict:
                return {"provider_id": "mock", "ejected": True}

        residency = ModelResidencyController(gpu, eject_after_use=True, settle_ms=0)
        with self.assertRaises(GpuError):
            asyncio.run(residency.finish("image", Unchanged()))
        self.assertTrue(residency.status()["halted"])


if __name__ == "__main__":
    unittest.main()
