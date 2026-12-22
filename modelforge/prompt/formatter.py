"""モデル別プロンプト形式への変換。"""

from __future__ import annotations

from typing import Any

# Multi-view の内部 ID を Planner の view キーへ写す。
VIEW_ALIASES = {
    "front": "front",
    "left": "left",
    "left_side": "left",
    "right": "right",
    "right_side": "right",
    "back": "back",
    "three_quarter": "three_quarter",
    "front_three_quarter": "three_quarter",
    "face_closeup": "face_closeup",
}


def format_prompt(
    payload: dict[str, Any],
    prompt_format: str,
    view_id: str | None = None,
) -> str:
    """Character Sheet Planner の指定ビューを文字列へ変換する。"""
    view = select_view(payload, view_id)
    positive = str(view.get("positive_prompt") or "").strip()
    selected = prompt_format if prompt_format in {
        "danbooru",
        "natural",
        "hybrid",
        "custom",
    } else "hybrid"
    # Custom と Natural はビューの positive_prompt をそのまま使う。
    if selected in {"custom", "natural"}:
        return positive
    tags = _identity_tags(payload)
    if selected == "danbooru":
        return ", ".join([positive, *tags] if positive else tags)
    if positive and tags:
        return f"{positive}, {', '.join(tags)}"
    return positive or ", ".join(tags)


def select_view(payload: dict[str, Any], view_id: str | None = None) -> dict[str, Any]:
    """指定ビュー、無ければ front を返す。"""
    views = payload.get("views") or {}
    if not isinstance(views, dict):
        return {}
    key = VIEW_ALIASES.get(str(view_id or "front"), "front")
    view = views.get(key) or views.get("front") or {}
    return view if isinstance(view, dict) else {}


def negative_for_view(payload: dict[str, Any], view_id: str | None = None) -> str:
    """指定ビューの negative_prompt を返す。"""
    view = select_view(payload, view_id)
    return str(view.get("negative_prompt") or "").strip()


def _identity_tags(payload: dict[str, Any]) -> list[str]:
    """Identity 仕様から補助タグを集める。空欄は足さない。"""
    identity = payload.get("character_identity") or {}
    if not isinstance(identity, dict):
        return []
    tags: list[str] = []
    for key in ("species", "hair", "eyes", "outfit"):
        text = str(identity.get(key) or "").strip()
        if text and text.lower() != "unknown" and text not in tags:
            tags.append(text)
    for item in identity.get("accessories") or []:
        text = str(item).strip()
        if text and text not in tags:
            tags.append(text)
    return tags
