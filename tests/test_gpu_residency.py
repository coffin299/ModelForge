"""低 VRAM 向けの順次ロードと eject を Mock で確認する。"""

from __future__ import annotations

import asyncio
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from modelforge.api.app import create_app
from modelforge.gpu.manager import GpuResourceManager
from modelforge.gpu.residency import ModelResidencyController
from modelforge.image.providers.mock import MockImageProvider
from modelforge.prompt.providers.mock import MockPromptProvider
from modelforge.threed.providers.mock import MockThreeDProvider

_ROOT = Path(__file__).resolve().parents[1]


class ResidencyControllerTests(unittest.TestCase):
    """役割をまたぐ eject の順序。"""

    def test_prepare_ejects_other_roles(self) -> None:
        gpu = GpuResourceManager(allow_unknown=True)
        residency = ModelResidencyController(gpu, eject_after_use=True, settle_ms=0)
        llm = MockPromptProvider()
        image = MockImageProvider(_ROOT / "generated")
        asyncio.run(llm.load_model({}))
        asyncio.run(image.load_model({}))
        residency.remember("llm", llm)
        residency.remember("image", image)
        asyncio.run(residency.prepare("threed"))
        self.assertFalse(llm.loaded)
        self.assertFalse(image.loaded)
        self.assertEqual(residency.loaded_roles(), [])
        asyncio.run(residency.finish("threed", owner_token=residency._owner_token))

    def test_finish_ejects_after_use(self) -> None:
        gpu = GpuResourceManager(allow_unknown=True)
        residency = ModelResidencyController(gpu, eject_after_use=True, settle_ms=0)
        image = MockImageProvider(_ROOT / "generated")
        asyncio.run(image.load_model({}))
        residency.remember("image", image)
        event = asyncio.run(residency.finish("image", image))
        self.assertIsNotNone(event)
        self.assertTrue(event["ejected"])
        self.assertFalse(image.loaded)

    def test_threed_mock_unload(self) -> None:
        provider = MockThreeDProvider(_ROOT / "generated" / "threed")
        asyncio.run(provider.load_model({}))
        self.assertTrue(provider.loaded)
        result = asyncio.run(provider.unload_model())
        self.assertTrue(result["ejected"])
        self.assertFalse(provider.loaded)


class ResidencyApiTests(unittest.TestCase):
    """API 経由で Enhance と生成のあと eject されること。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(create_app())

    def test_enhance_then_generate_ejects(self) -> None:
        enhanced = self.client.post(
            "/api/prompt/enhance",
            json={"user_input": "blue coat", "provider_id": "mock"},
        )
        self.assertEqual(enhanced.status_code, 200)
        enhance_body = enhanced.json()
        self.assertTrue(enhance_body["residency"]["ejected"])
        generated = self.client.post(
            "/api/image/generate",
            json={"provider_id": "mock", "positive_prompt": "api"},
        )
        self.assertEqual(generated.status_code, 200)
        self.assertTrue(generated.json()["residency"]["ejected"])
        status = self.client.get("/api/gpu/status")
        self.assertEqual(status.status_code, 200)
        body = status.json()
        self.assertTrue(body["eject_after_use"])
        self.assertEqual(body["loaded_roles"], [])

    def test_manual_eject(self) -> None:
        ejected = self.client.post("/api/gpu/eject")
        self.assertEqual(ejected.status_code, 200)
        self.assertIn("status", ejected.json())
        self.assertEqual(ejected.json()["status"]["loaded_roles"], [])


if __name__ == "__main__":
    unittest.main()
