"""テスト用 LLM。Character Sheet Planner 形式の JSON を返す。"""

from __future__ import annotations

import json
from typing import Any

from modelforge.prompt.providers.base import PromptEnhancementProvider
from modelforge.prompt.schema import VIEW_KEYS


class MockPromptProvider(PromptEnhancementProvider):
    """ユーザー入力を各ビューへ残した JSON を返す。"""

    provider_id = "mock"

    def __init__(self, fail: bool = False, invalid_json: bool = False) -> None:
        self.fail = fail
        self.invalid_json = invalid_json
        self.loaded = True

    async def get_status(self) -> dict[str, Any]:
        if self.fail:
            return {"provider_id": self.provider_id, "available": False}
        return {"provider_id": self.provider_id, "available": True, "loaded": self.loaded}

    async def load_model(self, config: dict[str, Any]) -> dict[str, Any]:
        self.loaded = True
        return {"loaded": True}

    async def unload_model(self) -> dict[str, Any]:
        self.loaded = False
        return {"loaded": False, "ejected": True, "provider_id": self.provider_id}

    async def enhance(self, request: dict[str, Any]) -> str:
        if self.fail:
            raise RuntimeError("LLM is stopped")
        if self.invalid_json:
            return "not-json"
        user_input = str(request.get("user_input") or "unknown character")
        views = {}
        for view_id in VIEW_KEYS:
            views[view_id] = {
                "description": f"{view_id} view of {user_input}",
                "positive_prompt": (
                    f"{user_input}, {view_id} view, character sheet, "
                    "plain background, even lighting"
                ),
                "negative_prompt": (
                    "different character identity, different clothing, "
                    "cropped feet, extra limbs, watermark"
                ),
            }
        payload = {
            "character_identity": {
                "name": "",
                "species": "unknown",
                "body_description": "unknown",
                "hair": user_input,
                "eyes": "unknown",
                "face": "unknown",
                "outfit": "unknown",
                "accessories": [],
                "distinctive_features": [],
                "asymmetry": [],
                "unknown_features": ["species", "eyes", "outfit"],
            },
            "global_generation_settings": {
                "style": "clean character model sheet",
                "background": "plain white or neutral background",
                "lighting": "even lighting",
                "camera": "orthographic-like",
                "pose": "neutral standing pose",
                "consistency_rules": ["same identity across views"],
            },
            "views": views,
            "validation_checklist": ["identity preserved", "all views present"],
            "uncertainties": ["details not provided by user"],
            "warnings": [],
        }
        return json.dumps(payload, ensure_ascii=False)
