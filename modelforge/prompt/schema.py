"""LLM 出力の JSON Schema 相当検証。"""

from __future__ import annotations

from typing import Any

from modelforge.errors import PromptError

# Character Sheet Planner が返す必須トップレベルキー。
REQUIRED_KEYS = (
    "character_identity",
    "global_generation_settings",
    "views",
    "validation_checklist",
    "uncertainties",
    "warnings",
)
IDENTITY_KEYS = (
    "name",
    "species",
    "body_description",
    "hair",
    "eyes",
    "face",
    "outfit",
    "accessories",
    "distinctive_features",
    "asymmetry",
    "unknown_features",
)
IDENTITY_LIST_KEYS = (
    "accessories",
    "distinctive_features",
    "asymmetry",
    "unknown_features",
)
SETTINGS_KEYS = (
    "style",
    "background",
    "lighting",
    "camera",
    "pose",
    "consistency_rules",
)
VIEW_KEYS = (
    "front",
    "left",
    "right",
    "back",
    "three_quarter",
    "face_closeup",
)
VIEW_FIELDS = ("description", "positive_prompt", "negative_prompt")
TOP_LIST_KEYS = ("validation_checklist", "uncertainties", "warnings")


def validate_prompt_payload(payload: Any) -> dict[str, Any]:
    """Character Sheet Planner の JSON を検証する。"""
    if not isinstance(payload, dict):
        raise PromptError("LLM 出力が JSON オブジェクトではありません。")
    missing = [key for key in REQUIRED_KEYS if key not in payload]
    if missing:
        raise PromptError(f"LLM 出力に不足キーがあります: {', '.join(missing)}")
    _validate_identity(payload["character_identity"])
    _validate_settings(payload["global_generation_settings"])
    _reject_blank_identity_and_settings(
        payload["character_identity"],
        payload["global_generation_settings"],
    )
    _validate_views(payload["views"])
    for key in TOP_LIST_KEYS:
        if not isinstance(payload[key], list):
            raise PromptError(f"{key} は配列である必要があります。")
        # 警告やチェック項目は文字列だけを受け入れる。
        if any(not isinstance(item, str) for item in payload[key]):
            raise PromptError(f"{key} の要素は文字列である必要があります。")
    return payload


def _validate_identity(identity: Any) -> None:
    """character_identity の型を確認する。"""
    if not isinstance(identity, dict):
        raise PromptError("character_identity はオブジェクトである必要があります。")
    missing = [key for key in IDENTITY_KEYS if key not in identity]
    if missing:
        raise PromptError(
            "character_identity に不足キーがあります: " + ", ".join(missing)
        )
    for key in IDENTITY_LIST_KEYS:
        if not isinstance(identity[key], list):
            raise PromptError(f"character_identity.{key} は配列である必要があります。")
        # accessories などに数値を入れさせない。
        if any(not isinstance(item, str) for item in identity[key]):
            raise PromptError(
                f"character_identity.{key} の要素は文字列である必要があります。"
            )
    for key in IDENTITY_KEYS:
        if key in IDENTITY_LIST_KEYS:
            continue
        if not isinstance(identity[key], str):
            raise PromptError(f"character_identity.{key} は文字列である必要があります。")


def _validate_settings(settings: Any) -> None:
    """global_generation_settings の型を確認する。"""
    if not isinstance(settings, dict):
        raise PromptError("global_generation_settings はオブジェクトである必要があります。")
    missing = [key for key in SETTINGS_KEYS if key not in settings]
    if missing:
        raise PromptError(
            "global_generation_settings に不足キーがあります: " + ", ".join(missing)
        )
    if not isinstance(settings["consistency_rules"], list):
        raise PromptError("consistency_rules は配列である必要があります。")
    if any(
        not isinstance(item, str) or not item.strip()
        for item in settings["consistency_rules"]
    ):
        raise PromptError("consistency_rules の要素は空でない文字列である必要があります。")
    for key in SETTINGS_KEYS:
        if key == "consistency_rules":
            continue
        if not isinstance(settings[key], str):
            raise PromptError(
                f"global_generation_settings.{key} は文字列である必要があります。"
            )


def _reject_blank_identity_and_settings(
    identity: dict[str, Any],
    settings: dict[str, Any],
) -> None:
    """identity と settings がすべて空の payload を拒否する。"""
    # 一部 unknown の空欄は許し、全体が空の穴埋めだけ拒否する。
    identity_blank = all(
        not str(identity.get(key) or "").strip()
        for key in IDENTITY_KEYS
        if key not in IDENTITY_LIST_KEYS
    )
    settings_blank = all(
        not str(settings.get(key) or "").strip()
        for key in SETTINGS_KEYS
        if key != "consistency_rules"
    )
    if identity_blank and settings_blank:
        raise PromptError("character_identity と global_generation_settings が空です。")


def _validate_views(views: Any) -> None:
    """必須ビューが欠けていないことを確認する。"""
    if not isinstance(views, dict):
        raise PromptError("views はオブジェクトである必要があります。")
    missing = [key for key in VIEW_KEYS if key not in views]
    if missing:
        raise PromptError(f"views に不足キーがあります: {', '.join(missing)}")
    for view_id in VIEW_KEYS:
        view = views[view_id]
        if not isinstance(view, dict):
            raise PromptError(f"views.{view_id} はオブジェクトである必要があります。")
        for field in VIEW_FIELDS:
            if field not in view or not isinstance(view[field], str):
                raise PromptError(
                    f"views.{view_id}.{field} は文字列である必要があります。"
                )
            # 空のプロンプトは後段の生成に使えない。
            if field != "description" and not str(view[field]).strip():
                raise PromptError(f"views.{view_id}.{field} が空です。")
