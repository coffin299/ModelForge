"""1 枚立ち絵の固定指定と、強化結果が生成に使われることの回帰テスト。"""

from __future__ import annotations

import asyncio
import unittest

from modelforge.prompt.composer import PromptComposer
from tests import test_image_system

_FIXED = "solo, full body, standing"


def _payload(positive: str) -> dict:
    """指定の Positive を持つ、最小の LLM 出力を作る。"""
    view = {"positive_prompt": positive, "negative_prompt": ""}
    return {"views": {"front": view, "face_closeup": view}, "character_identity": {}}


class SingleStandingPromptTests(unittest.TestCase):
    """固定指定は残り、シート指定は消える。"""

    def _compose(self, **request: object) -> str:
        """固定指定を付けて合成した Positive を返す。"""
        request.setdefault("fixed_positive", _FIXED)
        return PromptComposer().compose(request)["positive_prompt"]

    def test_fixed_prompt_leads_and_sheet_terms_are_removed(self) -> None:
        positive = self._compose(
            llm_payload=_payload(
                "full body character sheet, clean model sheet style, turnaround, silver hair"
            ),
            user_input="銀髪の女",
        )
        self.assertTrue(positive.startswith("solo, full body, standing, 銀髪の女"))
        self.assertNotIn("sheet", positive)
        self.assertNotIn("turnaround", positive)
        self.assertIn("clean style", positive)
        self.assertIn("silver hair", positive)

    def test_face_closeup_drops_full_body(self) -> None:
        positive = self._compose(
            llm_payload=_payload("portrait, standing pose"),
            view_id="face_closeup",
        )
        self.assertEqual(positive, "solo, portrait")


class GeneratePromptPriorityTests(unittest.TestCase):
    """Positive 欄の内容が、追加の指示で置き換わらない。"""

    # 生成マネージャの準備は、画像系テストと同じものを使う。
    setUp = test_image_system.ImageFlowTests.setUp

    def test_positive_field_is_not_replaced_by_extra_instruction(self) -> None:
        result = asyncio.run(
            self.generation.generate_now(
                {
                    "provider_id": "fake",
                    "positive_prompt": "enhanced silver hair",
                    "user_input": "short note",
                    "fixed_positive": _FIXED,
                    "fixed_negative": "multiple views",
                }
            )
        )
        metadata = result["metadata"]
        self.assertEqual(
            metadata["positive_prompt"], f"{_FIXED}, enhanced silver hair"
        )
        self.assertIn("multiple views", metadata["negative_prompt"])


if __name__ == "__main__":
    unittest.main()
