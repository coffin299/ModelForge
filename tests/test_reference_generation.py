"""方向を指定した生成と、参照画像に似せる生成の回帰テスト。"""

from __future__ import annotations

import asyncio
import importlib.util
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import uuid4

from modelforge.character.service import CharacterService
from modelforge.config import load_config
from modelforge.db.store import Database
from modelforge.errors import JobError, ProviderError
from modelforge.gpu.manager import GpuResourceManager
from modelforge.image.generation import GenerationManager
from modelforge.lora.service import LoraService
from modelforge.multiview.service import MultiViewService
from modelforge.registry import get_model, load_registry
from modelforge.storage import ensure_storage_dirs
from modelforge.workers.diffusers_worker import square_reference, validate_generation_settings
from tests.fakes import FakeImageProvider
from tests.samples import write_solid_png

_ROOT = Path(__file__).resolve().parents[1]


class ReferenceGenerationTests(unittest.TestCase):
    """指定した方向だけを作れることと、参照の選び方を確認する。"""

    def setUp(self) -> None:
        self.config = load_config(_ROOT)
        ensure_storage_dirs(self.config)
        db = Database(self.config.storage.runtime / f"refgen_{uuid4().hex}.sqlite3")
        self.characters = CharacterService(db, self.config)
        self.generation = GenerationManager(
            self.config,
            db,
            GpuResourceManager(allow_unknown=True),
            self.characters,
            LoraService(db, self.config),
        )
        self.multi = MultiViewService(db, self.generation, self.characters)
        self.character_id = self.characters.create("Ref")["character_id"]

    def _add_reference(self, view_id: str) -> str:
        path = self.config.storage.generated / f"{view_id}_{uuid4().hex}.png"
        write_solid_png(path, 64, 96)
        self.characters.add_reference(
            self.character_id, str(path), view_id=view_id, approved=True
        )
        return str(path.resolve())

    def _generate(self, view_id: str, **extra: Any) -> tuple[dict[str, Any], list[str]]:
        seen: list[str] = []
        original = FakeImageProvider.generate

        async def capture(provider: FakeImageProvider, request: dict) -> dict:
            seen.extend(request.get("reference_images") or [])
            return await original(provider, request)

        session_id = self.multi.create_session(self.character_id)["session_id"]
        with patch.object(FakeImageProvider, "generate", capture):
            generated = asyncio.run(
                self.multi.generate_next(
                    session_id,
                    {"provider_id": "fake", "positive_prompt": "hero", **extra},
                    require_approval=False,
                    view_id=view_id,
                )
            )
        return generated, [str(Path(item).resolve()) for item in seen]

    def test_requested_view_only_and_unknown_view(self) -> None:
        generated, _ = self._generate("back")
        self.assertEqual(generated["view"]["view_id"], "back")
        with self.assertRaises(JobError):
            self._generate("upside_down")

    def test_view_reference_falls_back_to_front(self) -> None:
        front = self._add_reference("front")
        left = self._add_reference("left")
        _, seen = self._generate("left_side", use_reference=True)
        self.assertEqual(seen, [left])
        generated, seen = self._generate("back", use_reference=True)
        self.assertEqual(seen, [front])
        metadata = generated["generation"]["metadata"]
        self.assertEqual(str(Path(metadata["reference_image"]).resolve()), front)

    def test_missing_reference_is_an_error(self) -> None:
        with self.assertRaisesRegex(ProviderError, "参照画像がありません"):
            self._generate("front", use_reference=True)

    def test_unsupported_provider_is_an_error(self) -> None:
        self._add_reference("front")

        async def no_reference(provider: FakeImageProvider) -> dict:
            return {"lora": True, "reference_images": False}

        with patch.object(FakeImageProvider, "get_capabilities", no_reference):
            with self.assertRaisesRegex(ProviderError, "IP-Adapter"):
                self._generate("front", use_reference=True)


class AdapterDefinitionTests(unittest.TestCase):
    """取得定義と Worker の入力確認。"""

    def test_registry_entry_is_verifiable(self) -> None:
        model = get_model(
            load_registry(_ROOT / "configs" / "models" / "registry.yaml"), "ip-adapter"
        )
        self.assertEqual(len(model.source["revision"]), 40)
        for spec in model.files:
            # 大きなファイルはハッシュで確認する。
            if spec.size_bytes > 1_000_000:
                self.assertEqual(len(spec.sha256 or ""), 64, spec.filename)

    def test_reference_scale_range(self) -> None:
        self.assertEqual(validate_generation_settings({})["reference_scale"], 0.5)
        with self.assertRaises(RuntimeError):
            validate_generation_settings({"reference_scale": 1.5})

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow が無い環境")
    def test_tall_reference_is_padded_not_cropped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tall.png"
            write_solid_png(path, 40, 100, (10, 20, 30))
            image = square_reference(path)
        self.assertEqual(image.size, (100, 100))
        self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(image.getpixel((50, 50)), (10, 20, 30))


if __name__ == "__main__":
    unittest.main()
