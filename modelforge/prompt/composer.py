"""Identity Lock と固定指定を LLM 出力より優先して合成する。"""

from __future__ import annotations

from typing import Any

from modelforge.prompt.formatter import format_prompt, negative_for_view


class PromptComposer:
    """最終プロンプトを組み立てる。LLM 出力を無条件採用しない。"""

    def compose(self, request: dict[str, Any]) -> dict[str, Any]:
        llm_payload = request.get("llm_payload") or {}
        identity_lock = request.get("identity_lock") or {}
        user_explicit = str(request.get("user_input") or "").strip()
        fixed_positive = str(request.get("fixed_positive") or "").strip()
        fixed_negative = str(request.get("fixed_negative") or "").strip()
        prompt_format = str(request.get("prompt_format") or "hybrid")
        auto_negative = bool(request.get("auto_negative", True))
        view_id = str(request.get("view_id") or "front")
        trigger_words = [
            str(item).strip()
            for item in (request.get("trigger_words") or [])
            if str(item).strip()
        ]

        warnings: list[str] = list(llm_payload.get("warnings") or [])
        lock_phrases = _lock_phrases(identity_lock)
        llm_positive = (
            format_prompt(llm_payload, prompt_format, view_id) if llm_payload else ""
        )

        # Identity Lock が LLM 出力に無い場合は警告し、Composer 側で補う。
        for phrase in lock_phrases:
            haystack = " ".join(
                [
                    llm_positive,
                    str((llm_payload.get("character_identity") or {}).get("hair") or ""),
                    str((llm_payload.get("character_identity") or {}).get("eyes") or ""),
                    str((llm_payload.get("character_identity") or {}).get("outfit") or ""),
                ]
            )
            if llm_positive and phrase.lower() not in haystack.lower():
                warnings.append(f"Identity Lock を維持するため補完しました: {phrase}")

        # 下位の矛盾句は落とし、Identity Lock を最終プロンプトの正とする。
        user_explicit = _drop_conflicts(user_explicit, identity_lock)
        fixed_positive = _drop_conflicts(fixed_positive, identity_lock)
        llm_positive = _drop_conflicts(llm_positive, identity_lock)
        parts: list[str] = []
        for group in (
            lock_phrases,
            [user_explicit] if user_explicit else [],
            [fixed_positive] if fixed_positive else [],
            [llm_positive] if llm_positive else [],
            trigger_words,
        ):
            for item in group:
                if item and item not in parts:
                    parts.append(item)

        positive = _dedupe_prompt(", ".join(parts))
        negative_parts = []
        if request.get("user_negative"):
            negative_parts.append(str(request["user_negative"]).strip())
        if fixed_negative:
            negative_parts.append(fixed_negative)
        llm_negative = negative_for_view(llm_payload, view_id) if llm_payload else ""
        if auto_negative and llm_negative:
            negative_parts.append(llm_negative)
        negative = _dedupe_prompt(", ".join(item for item in negative_parts if item))

        return {
            "positive_prompt": positive,
            "negative_prompt": negative,
            "warnings": warnings,
            "locked_phrases": lock_phrases,
            "prompt_format": prompt_format,
            "view_id": view_id,
            "views": llm_payload.get("views") or {},
            "character_identity": llm_payload.get("character_identity") or {},
            "uncertainties": llm_payload.get("uncertainties") or [],
        }


def _dedupe_prompt(text: str) -> str:
    """カンマ区切りの重複句を順序維持で除く。"""
    seen: list[str] = []
    for raw in text.split(","):
        item = raw.strip()
        if item and item not in seen:
            seen.append(item)
    return ", ".join(seen)


_HAIR_COLORS = (
    "red",
    "blue",
    "silver",
    "black",
    "white",
    "blonde",
    "brown",
    "pink",
    "green",
    "purple",
    "gold",
    "teal",
    "cyan",
    "orange",
    "crimson",
    "navy",
    "violet",
    "lavender",
    "auburn",
    "gray",
    "grey",
)
_EYE_COLORS = _HAIR_COLORS + ("amber",)
_OUTFIT_HINTS = ("coat", "dress", "shirt", "armor", "robe", "jacket", "uniform")


def _drop_conflicts(text: str, identity_lock: dict[str, Any]) -> str:
    """Lock と矛盾する髪色・目色の句を下位テキストから除く。"""
    if not text:
        return ""
    kept: list[str] = []
    hair = str(identity_lock.get("hair_color") or "").lower()
    eyes = str(identity_lock.get("eye_color") or "").lower()
    for raw in text.split(","):
        item = raw.strip()
        if not item:
            continue
        lowered = item.lower()
        # 髪色 Lock があるとき、別色の hair 句は採用しない。
        if hair and "hair" in lowered and _conflicts_with_lock(lowered, hair, _HAIR_COLORS):
            continue
        # 目色 Lock があるとき、別色の eye 句は採用しない。
        if eyes and "eye" in lowered and _conflicts_with_lock(lowered, eyes, _EYE_COLORS):
            continue
        outfit = str(identity_lock.get("outfit") or "").lower()
        # 衣装 Lock と違う服の句は採用しない。
        if outfit and any(hint in lowered for hint in _OUTFIT_HINTS):
            if outfit not in lowered and not any(
                token and token in lowered for token in outfit.split()
            ):
                continue
        kept.append(item)
    return ", ".join(kept)


def _conflicts_with_lock(phrase: str, locked: str, colors: tuple[str, ...]) -> bool:
    """Lock と矛盾する色指定かを返す。"""
    phrase_colors = [color for color in colors if color in phrase]
    # 色語が無ければ矛盾とはみなさない。
    if not phrase_colors:
        return False
    # Lock に含まれない色があれば矛盾。
    return any(color not in locked for color in phrase_colors)


def _lock_phrases(identity_lock: dict[str, Any]) -> list[str]:
    phrases: list[str] = []
    for key, value in identity_lock.items():
        if value in (None, "", [], {}):
            continue
        if isinstance(value, list):
            phrases.extend(str(item) for item in value if str(item).strip())
        else:
            phrases.append(str(value).strip())
    return phrases
