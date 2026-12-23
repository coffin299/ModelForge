"""複数視点の一括生成と、向きのプロンプトの回帰テスト。"""

from __future__ import annotations

import asyncio
import unittest
from pathlib import Path
from uuid import uuid4

from modelforge.character.service import CharacterService
from modelforge.config import load_config
from modelforge.db.store import Database
from modelforge.gpu.manager import GpuResourceManager
from modelforge.image.generation import GenerationManager
from modelforge.lora.service import LoraService
from modelforge.multiview.planner import DEFAULT_VIEWS
from modelforge.multiview.service import MultiViewService
from modelforge.prompt.composer import PromptComposer
from modelforge.storage import ensure_storage_dirs

_ROOT = Path(__file__).resolve().parents[1]
# 強化後に Positive 欄へ入る、正面向けの指定を含む例。
_ENHANCED = (
    "solo, full body, standing, white hair, yellow eyes, facing forward, "
    "looking at viewer, clear facial features, floppy cat ears, front view"
)


class ViewPromptTests(unittest.TestCase):
    """ビューごとの向きが、先頭に入り矛盾する語が外れることを確認する。"""

    def test_back_view_is_first_and_face_terms_are_removed(self) -> None:
        composed = PromptComposer().compose(
            {
                "user_input": _ENHANCED,
                "identity_lock": {"eye_color": "yellow eyes"},
                "user_negative": "back view, lowres",
                "view_id": "back",
                "view_prompt": "from behind, back view, facing away",
                "view_negative": "front view, face",
            }
        )
        positive = composed["positive_prompt"]
        self.assertTrue(positive.startswith("from behind, back view, facing away, "))
        for phrase in ("eyes", "facial", "facing forward", "viewer", "front view"):
            self.assertNotIn(phrase, positive)
        self.assertIn("floppy cat ears", positive)
        # このビュー自身を打ち消す Negative は残さない。
        self.assertEqual(composed["negative_prompt"], "front view, face, lowres")

    def test_single_image_is_not_filtered(self) -> None:
        composed = PromptComposer().compose({"user_input": _ENHANCED})
        self.assertIn("looking at viewer", composed["positive_prompt"])
        self.assertIn("yellow eyes", composed["positive_prompt"])


class AutoMultiViewTests(unittest.TestCase):
    """承認を待たずに全方向を生成できることを確認する。"""

    def setUp(self) -> None:
        self.config = load_config(_ROOT)
        ensure_storage_dirs(self.config)
        db = Database(self.config.storage.runtime / f"mvauto_{uuid4().hex}.sqlite3")
        characters = CharacterService(db, self.config)
        generation = GenerationManager(
            self.config,
            db,
            GpuResourceManager(allow_unknown=True),
            characters,
            LoraService(db, self.config),
        )
        self.multi = MultiViewService(db, generation, characters)

    def test_all_views_are_generated_without_approval(self) -> None:
        session_id = self.multi.create_session()["session_id"]
        for view in DEFAULT_VIEWS:
            generated = asyncio.run(
                self.multi.generate_next(
                    session_id,
                    {"provider_id": "fake", "positive_prompt": _ENHANCED},
                    require_approval=False,
                )
            )
            self.assertEqual(generated["view"]["view_id"], view["view_id"])
            prompt = generated["generation"]["metadata"]["positive_prompt"]
            self.assertTrue(prompt.startswith(view["view_prompt"]), prompt)
        results = self.multi.get_session(session_id)["results"]
        self.assertEqual(len(results), len(DEFAULT_VIEWS))
        # 自動生成しただけでは承認されない。
        self.assertTrue(all(item["approved"] is None for item in results))


if __name__ == "__main__":
    unittest.main()
