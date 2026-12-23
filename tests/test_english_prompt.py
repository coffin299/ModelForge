"""日本語などの指示から、英語のプロンプトを作る回帰テスト。"""

from __future__ import annotations

import asyncio
import json
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

from modelforge.api.app import create_app
from modelforge.character.service import CharacterService
from modelforge.config import load_config
from modelforge.db.store import Database
from modelforge.errors import PromptError
from modelforge.prompt.enhancer import PromptEnhancer, contains_non_english
from modelforge.prompt.system_prompt import SystemPromptManager
from tests.fakes import FakePromptProvider

_ROOT = Path(__file__).resolve().parents[1]


class _ScriptedProvider(FakePromptProvider):
    """呼ばれるたびに、指定した順の応答を返す LLM の代役。"""

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        super().__init__()
        self.replies = replies
        self.prompts: list[str] = []

    async def enhance(self, request: dict[str, Any]) -> str:
        self.prompts.append(request["user_prompt"])
        # 最後の応答は、呼ばれ続けても繰り返す。
        reply = self.replies[min(len(self.prompts), len(self.replies)) - 1]
        return json.dumps(reply, ensure_ascii=False)


def _payload(text: str, **extra: Any) -> dict[str, Any]:
    """代役の JSON を元に、翻訳欄などを足した応答を作る。"""
    raw = asyncio.run(FakePromptProvider().enhance({"user_input": text}))
    return {**json.loads(raw), **extra}


def _enhance(provider: _ScriptedProvider, request: dict[str, Any]) -> dict[str, Any]:
    """本番の指示文を使ってエンハンスする。"""
    enhancer = PromptEnhancer(
        provider,
        SystemPromptManager(_ROOT / "configs" / "prompts" / "enhance_v2.txt"),
        repair_attempts=2,
    )
    return asyncio.run(enhancer.enhance(request))


class EnglishPromptTests(unittest.TestCase):
    """多言語の指示を受けて、出力は英語だけになることを確認する。"""

    def test_detects_other_languages_but_not_accented_latin(self) -> None:
        for text in ("銀髪", "ねこみみ", "검은 머리", "рыжие волосы", "silver hair、blue eyes"):
            self.assertTrue(contains_non_english(text), text)
        self.assertFalse(contains_non_english("café dress, 1girl, (blue eyes:1.2)"))

    def test_retries_until_output_is_english(self) -> None:
        japanese = _payload("銀髪の少女", user_input_en="1girl, silver hair")
        english = _payload("silver hair", user_input_en="1girl, silver hair")
        provider = _ScriptedProvider([japanese, english])
        payload = _enhance(provider, {"user_input": "銀髪の少女"})
        self.assertEqual(payload["user_input_en"], "1girl, silver hair")
        self.assertEqual(len(provider.prompts), 2)
        # やり直しでは、元の指示も渡して翻訳できるようにする。
        self.assertIn("銀髪の少女", provider.prompts[1])

    def test_missing_translation_is_an_error(self) -> None:
        provider = _ScriptedProvider([_payload("silver hair")])
        with self.assertRaisesRegex(PromptError, "英語にできませんでした"):
            _enhance(provider, {"user_input": "銀髪の少女"})
        self.assertEqual(len(provider.prompts), 3)

    def test_english_input_is_kept_as_written(self) -> None:
        provider = _ScriptedProvider([_payload("blue coat", user_input_en="navy jacket")])
        payload = _enhance(provider, {"user_input": "blue coat"})
        self.assertEqual(payload["user_input_en"], "blue coat")

    def test_api_composes_translated_input_and_lock(self) -> None:
        reply = _payload(
            "silver hair",
            user_input_en="silver hair, cat ears",
            identity_lock_en={"eye_color": "red eyes"},
        )
        with patch(
            "modelforge.api.app.LlamaCppPromptProvider",
            lambda *args, **kwargs: _ScriptedProvider([reply]),
        ):
            client = TestClient(create_app())
            character = client.post("/api/characters", json={"name": "english"}).json()
            character_id = character["character_id"]
            client.post(
                f"/api/characters/{character_id}/identity-lock",
                json={"locks": {"eye_color": "赤い目"}},
            )
            response = client.post(
                "/api/prompt/enhance",
                json={"user_input": "銀髪、猫耳", "character_id": character_id},
            )
        self.assertEqual(response.status_code, 200, response.text)
        composed = response.json()["composed"]
        for phrase in ("silver hair", "cat ears", "red eyes"):
            self.assertIn(phrase, composed["positive_prompt"])
        self.assertFalse(contains_non_english(composed["positive_prompt"]))
        self.assertFalse(contains_non_english(composed["negative_prompt"]))

        # 生成でも英訳した Lock を使い、Lock を書き換えたら古い訳は使わない。
        config = load_config(_ROOT)
        service = CharacterService(Database(config.image.db_path), config)
        self.assertEqual(
            service.get_english_locks(character_id), {"eye_color": "red eyes"}
        )
        service.set_locks(character_id, {"eye_color": "青い目"})
        self.assertEqual(
            service.get_english_locks(character_id), {"eye_color": "青い目"}
        )


if __name__ == "__main__":
    unittest.main()
