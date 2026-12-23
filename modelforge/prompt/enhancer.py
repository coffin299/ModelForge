"""LLM 呼び出し、JSON 修復、検証。"""

from __future__ import annotations

import json
import re
from typing import Any

from modelforge.errors import PromptError
from modelforge.prompt.providers.base import PromptEnhancementProvider
from modelforge.prompt.schema import validate_prompt_payload
from modelforge.prompt.system_prompt import SystemPromptManager

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class PromptEnhancer:
    """ユーザー入力を失わずにエンハンスする。"""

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
                    else _repair_instruction(raw),
                    "user_input": request.get("user_input", ""),
                }
            )
            try:
                payload = validate_prompt_payload(_parse_json(raw))
                payload["raw"] = raw
                return payload
            except (PromptError, json.JSONDecodeError, ValueError) as exc:
                last_error = exc
        raise PromptError(
            "LLM 出力を JSON として検証できませんでした。"
            f" ユーザー入力は保持されています: {request.get('user_input', '')}"
        ) from last_error


def _build_user_prompt(request: dict[str, Any]) -> str:
    mode = str(request.get("mode") or "balanced")
    locks = request.get("identity_lock") or {}
    return (
        f"Enhancement mode: {mode}\n"
        f"Prompt format: {request.get('prompt_format', 'hybrid')}\n"
        f"Identity lock: {json.dumps(locks, ensure_ascii=False)}\n"
        f"User input:\n{request.get('user_input', '')}\n"
        "Return valid JSON only using the Character Sheet Planner schema. "
        "Required keys: character_identity, global_generation_settings, "
        "views.front, views.left, views.right, views.back, "
        "views.three_quarter, views.face_closeup, validation_checklist, "
        "uncertainties, warnings."
    )


def _repair_instruction(previous: str) -> str:
    return (
        "The previous output was invalid. Return valid JSON only.\n"
        f"Previous output:\n{previous}"
    )


def _parse_json(raw: str) -> Any:
    text = raw.strip()
    text = _FENCE.sub("", text).strip()
    return json.loads(text)
