"""右側面を左側面の左右反転で作る回帰テスト。"""

from __future__ import annotations

import asyncio
import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from modelforge.character.service import CharacterService
from modelforge.config import load_config
from modelforge.db.store import Database
from modelforge.errors import JobError
from modelforge.gpu.manager import GpuResourceManager
from modelforge.image.generation import GenerationManager
from modelforge.image.providers.diffusers_provider import DiffusersWorkerProvider
from modelforge.lora.service import LoraService
from modelforge.multiview.service import MultiViewService
from modelforge.storage import ensure_storage_dirs
from modelforge.workers.diffusers_worker import mirror_image

_ROOT = Path(__file__).resolve().parents[1]


async def _copy_instead(_self, source: Path, destination: Path) -> None:
    """独立環境が無くても確かめられるよう、反転の代わりに複製する。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


class MirrorSideTests(unittest.TestCase):
    """反転元の選び方と、結果の記録を確認する。"""

    def setUp(self) -> None:
        config = load_config(_ROOT)
        ensure_storage_dirs(config)
        db = Database(config.storage.runtime / f"mirror_{uuid4().hex}.sqlite3")
        characters = CharacterService(db, config)
        generation = GenerationManager(
            config,
            db,
            GpuResourceManager(allow_unknown=True),
            characters,
            LoraService(db, config),
        )
        self.multi = MultiViewService(db, generation, characters)
        self.session_id = self.multi.create_session()["session_id"]

    def _generate(self, view_id: str, **extra):
        request = {"provider_id": "fake", "positive_prompt": "solo, 1girl", **extra}
        return asyncio.run(
            self.multi.generate_next(
                self.session_id, request, require_approval=False, view_id=view_id
            )
        )

    def test_right_side_is_mirrored_from_the_left_side(self) -> None:
        left = self._generate("left_side", mirror_side=True)
        with patch.object(DiffusersWorkerProvider, "mirror", _copy_instead):
            right = self._generate("right_side", mirror_side=True)
        self.assertEqual(right["view"]["view_id"], "right_side")
        metadata = right["generation"]["metadata"]
        self.assertEqual(metadata["mirrored_from"], left["generation"]["image_path"])
        self.assertTrue(right["generation"]["result_id"])

    def test_right_side_needs_a_left_side_when_mirroring(self) -> None:
        with self.assertRaisesRegex(JobError, "先に「左側面」"):
            self._generate("right_side", mirror_side=True)

    def test_right_side_is_generated_when_mirroring_is_off(self) -> None:
        right = self._generate("right_side")
        prompt = right["generation"]["metadata"]["positive_prompt"]
        self.assertIn("facing right", prompt)

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow が無い環境")
    def test_worker_flips_pixels_and_keeps_the_source(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.png"
            output = Path(directory) / "out" / "mirrored.png"
            image = Image.new("RGB", (2, 1), (255, 0, 0))
            image.putpixel((1, 0), (0, 0, 255))
            image.save(source)
            mirror_image(source, output)
            with Image.open(output) as flipped:
                self.assertEqual(flipped.getpixel((0, 0)), (0, 0, 255))
            with Image.open(source) as original:
                self.assertEqual(original.getpixel((0, 0)), (255, 0, 0))


if __name__ == "__main__":
    unittest.main()
