"""LLM 呼び出し、JSON 修復、検証。"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

from modelforge.errors import PromptError
from modelforge.prompt.providers.base import PromptEnhancementProvider
from modelforge.prompt.schema import validate_prompt_payload
from modelforge.prompt.system_prompt import SystemPromptManager

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
# 日本語や中国語で使う句読点と全角記号。
_WIDE_PUNCTUATION = re.compile(r"[\u3000-\u303f\uff00-\uffef]")


class _NotEnglishError(PromptError):
    """LLM の出力に英語以外が残った。"""


class PromptEnhancer:
    """ユーザー入力を失わずに、英語のプロンプトへエンハンスする。"""

    def __init__(
        self,
        provider: PromptEnhancementProvider,
        system_prompts: SystemPromptManager,
        repair_attempts: int = 2,
    ) -> None:
        self.provider = provider
        self.system_prompts = system_prompts
        self.repair_attempts = repair_attempts

    async def enhance(self, request: dict[str, Any]) -> dict[str, Any]:
        status = await self.provider.get_status()
        if not status.get("available"):
            # モデル違いなどの理由があれば、そのまま伝える。
            raise PromptError(
                status.get("detail") or "LLM が停止しているためエンハンスできません。"
            )
        system_prompt = self.system_prompts.load()
        user_prompt = _build_user_prompt(request)
        last_error: Exception | None = None
        raw = ""
        for attempt in range(self.repair_attempts + 1):
            raw = await self.provider.enhance(
                {
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt
                    if attempt == 0
                    else _repair_instruction(raw, user_prompt, last_error),
                    "user_input": request.get("user_input", ""),
                }
            )
            try:
                payload = validate_prompt_payload(_parse_json(raw))
                # 翻訳欄を揃え、英語以外が残っていればやり直す。
                _require_english(payload, request)
                payload["raw"] = raw
                return payload
            except (PromptError, json.JSONDecodeError, ValueError) as exc:
                last_error = exc
        reason = (
            "LLM の出力を英語にできませんでした。もう一度試すか、別の LLM モデルを選んでください。"
            if isinstance(last_error, _NotEnglishError)
            else "LLM 出力を JSON として検証できませんでした。"
        )
        raise PromptError(
            f"{reason} ユーザー入力は保持されています: {request.get('user_input', '')}"
        ) from last_error


def contains_non_english(text: str) -> bool:
    """英字（アクセント付きを含む）以外の文字か、全角記号があるかを返す。"""
    if _WIDE_PUNCTUATION.search(text):
        return True
    # 数字と半角記号は言語を問わないので、文字だけを調べる。
    return any(
        char.isalpha() and not unicodedata.name(char, "").startswith("LATIN")
        for char in text
    )


def _require_english(payload: dict[str, Any], request: dict[str, Any]) -> None:
    """合成に使う英語版の入力と Lock を揃え、出力全体が英語か確認する。"""
    user_input = str(request.get("user_input") or "")
    # 英語の指示はそのまま使い、言い換えられないようにする。
    if not contains_non_english(user_input):
        payload["user_input_en"] = user_input
    elif not _has_text(payload.get("user_input_en")):
        raise _NotEnglishError("user_input_en is missing.")

    locks = dict(request.get("identity_lock") or {})
    translated = payload.get("identity_lock_en")
    for key, value in locks.items():
        # 英語の Lock はそのまま使う。
        if not contains_non_english(json.dumps(value, ensure_ascii=False)):
            continue
        english = translated.get(key) if isinstance(translated, dict) else None
        # 配列の Lock は配列のまま受け取る。
        if not _has_text(english) or isinstance(english, list) != isinstance(value, list):
            raise _NotEnglishError(f"identity_lock_en.{key} is missing.")
        locks[key] = english
    payload["identity_lock_en"] = locks

    if contains_non_english(json.dumps(payload, ensure_ascii=False)):
        raise _NotEnglishError("Some string values are not written in English.")


def _has_text(value: Any) -> bool:
    """空でない文字列、または文字列の配列かを返す。"""
    items = value if isinstance(value, list) else [value]
    return bool(items) and all(isinstance(item, str) and item.strip() for item in items)


def _build_user_prompt(request: dict[str, Any]) -> str:
    mode = str(request.get("mode") or "balanced")
    locks = request.get("identity_lock") or {}
    return (
        f"Enhancement mode: {mode}\n"
        f"Prompt format: {request.get('prompt_format', 'hybrid')}\n"
        f"Identity lock: {json.dumps(locks, ensure_ascii=False)}\n"
        f"User input:\n{request.get('user_input', '')}\n"
        "The user input may be Japanese or any other language. Translate every "
        "character feature into English without dropping or changing any of them. "
        "Write every string value in English only. "
        "Set user_input_en to the English translation of the user input as "
        "comma-separated phrases, and identity_lock_en to the Identity lock with "
        "the same keys and English values. "
        "Return valid JSON only using the Character Sheet Planner schema. "
        "Required keys: character_identity, global_generation_settings, "
        "views.front, views.left, views.right, views.back, "
        "views.three_quarter, views.face_closeup, validation_checklist, "
        "uncertainties, warnings, user_input_en, identity_lock_en."
    )


def _repair_instruction(previous: str, user_prompt: str, error: Exception | None) -> str:
    # 翻訳し直せるように、元の依頼も一緒に渡す。
    return (
        f"The previous output was rejected: {error}\n"
        "Return valid JSON only, using the same keys, with every string value in English.\n"
        f"Original request:\n{user_prompt}\n"
        f"Previous output:\n{previous}"
    )


def _parse_json(raw: str) -> Any:
    text = raw.strip()
    text = _FENCE.sub("", text).strip()
    return json.loads(text)
