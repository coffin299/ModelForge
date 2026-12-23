"""Identity Lock と固定指定を LLM 出力より優先して合成する。"""

from __future__ import annotations

import re
from typing import Any

from modelforge.prompt.formatter import format_prompt, negative_for_view

# 1 枚の中に複数の立ち姿を並べさせる語。LLM の出力からは取り除く。
_SHEET_TERMS = re.compile(
    r"\b(?:(?:character|model|reference|design)\s*sheets?|turn[\s-]?arounds?"
    r"|multiple\s+views?|multi[\s-]?views?)\b",
    re.IGNORECASE,
)
# 顔アップでは使えない、全身の立ち絵向けの語。
_FULL_BODY_TERMS = re.compile(r"full[\s-]?body|standing", re.IGNORECASE)
# 横や後ろのビューと矛盾する、正面向けの語。
_FRONT_TERMS = re.compile(
    r"^front$|\bfront[\s-]?(?:view|facing)\b|\bfrom\s+(?:the\s+)?front\b"
    r"|\bfacing\s+(?:forward|front|(?:the\s+)?(?:viewer|camera))\b"
    r"|\blooking\s+(?:at|toward)\s+(?:the\s+)?(?:viewer|camera)\b"
    r"|\bstraight[\s-]?on\b",
    re.IGNORECASE,
)
# 後ろ姿では見えない、顔の語。
_FACE_TERMS = re.compile(
    r"\b(?:eyes?|face|facial|mouth|blush|expression|eyebrows?|eyelashes|smil\w*)\b",
    re.IGNORECASE,
)
# ビューごとに Positive から除く語。
_VIEW_EXCLUDED = {
    "front_three_quarter": (_FRONT_TERMS,),
    "left_side": (_FRONT_TERMS,),
    "right_side": (_FRONT_TERMS,),
    "back": (_FRONT_TERMS, _FACE_TERMS),
    "face_closeup": (_FULL_BODY_TERMS,),
}
# ビューごとに Negative から除く語。そのビュー自身の向きは打ち消さない。
_SIDE_TERMS = re.compile(r"\bfrom\s+(?:the\s+)?side\b|\bside\s+view\b|\bprofile\b", re.IGNORECASE)
_VIEW_NEGATIVE_EXCLUDED = {
    "front_three_quarter": re.compile(r"three[\s-]?quarter", re.IGNORECASE),
    "left_side": _SIDE_TERMS,
    "right_side": _SIDE_TERMS,
    "back": re.compile(
        r"\bfrom\s+behind\b|\b(?:back|rear)\s+view\b|\bfacing\s+away\b", re.IGNORECASE
    ),
}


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
        # LLM が足したシート指定は、1 枚立ち絵の固定指定と矛盾するので除く。
        llm_positive = _strip_sheet_terms(llm_positive)
        parts: list[str] = []
        for group in (
            # CLIP は後ろが切り捨てられるので、固定指定を先頭に置く。
            [fixed_positive] if fixed_positive else [],
            lock_phrases,
            [user_explicit] if user_explicit else [],
            [llm_positive] if llm_positive else [],
            trigger_words,
        ):
            for item in group:
                if item and item not in parts:
                    parts.append(item)

        positive = _dedupe_prompt(", ".join(parts))
        # ビューと矛盾する句を外す。
        excluded = _VIEW_EXCLUDED.get(view_id, ())
        positive = ", ".join(
            item
            for item in positive.split(", ")
            if not any(pattern.search(item) for pattern in excluded)
        )
        # CLIP は後ろが切り捨てられるので、向きの指定は一番前に置く。
        view_prompt = str(request.get("view_prompt") or "").strip()
        if view_prompt:
            positive = _dedupe_prompt(f"{view_prompt}, {positive}")
        negative_parts = []
        if fixed_negative:
            negative_parts.append(fixed_negative)
        if request.get("user_negative"):
            negative_parts.append(str(request["user_negative"]).strip())
        llm_negative = negative_for_view(llm_payload, view_id) if llm_payload else ""
        if auto_negative and llm_negative:
            negative_parts.append(llm_negative)
        negative = _drop_conflicts(
            _dedupe_prompt(", ".join(item for item in negative_parts if item)),
            identity_lock,
            negative=True,
        )
        # 正面向けに作った Negative が、このビューの向きを打ち消さないようにする。
        own_direction = _VIEW_NEGATIVE_EXCLUDED.get(view_id)
        if own_direction:
            negative = ", ".join(
                item for item in negative.split(", ") if not own_direction.search(item)
            )
        view_negative = str(request.get("view_negative") or "").strip()
        if view_negative:
            negative = _dedupe_prompt(f"{view_negative}, {negative}")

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


def _strip_sheet_terms(text: str) -> str:
    """シート系の語だけを消し、同じ句に残る説明は保つ。"""
    cleaned = (
        " ".join(_SHEET_TERMS.sub(" ", item).split()) for item in text.split(",")
    )
    # 語を消して空になった句は残さない。
    return ", ".join(item for item in cleaned if item)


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
    "azure",
    "navy",
    "violet",
    "lavender",
    "auburn",
    "gray",
    "grey",
    "magenta",
    "turquoise",
    "indigo",
    "maroon",
    "beige",
    "ivory",
    "coral",
    "mint",
    "olive",
    "peach",
)
_EYE_COLORS = _HAIR_COLORS + ("amber",)
_OUTFIT_HINTS = ("coat", "dress", "shirt", "armor", "robe", "jacket", "uniform")
_HAIR_HINTS = ("hair", "髪")
_EYE_HINTS = ("eye", "瞳", "目")
_HAIRSTYLE_HINTS = (
    "long hair",
    "short hair",
    "ponytail",
    "twintail",
    "bob cut",
    "ロング",
    "ショート",
    "長い髪",
    "短い髪",
)
_HAIRSTYLE_GROUPS = (
    ("long hair", "長い髪", "ロング"),
    ("short hair", "短い髪", "ショート"),
    ("ponytail",),
    ("twintail",),
    ("bob cut",),
)
_BODY_HINTS = ("muscular", "slim", "petite", "tall", "short body", "筋肉", "長身")
_ACCESSORY_HINTS = (
    "accessory",
    "glasses",
    "necklace",
    "earrings",
    "earring",
    "hat",
    "ring",
    "bracelet",
    "眼鏡",
    "ネックレス",
    "ピアス",
    "帽子",
)
_NON_COLOR_WORDS = {
    "long",
    "short",
    "wavy",
    "curly",
    "messy",
    "straight",
    "the",
    "a",
    "an",
    "with",
    "and",
}
_JA_COLOR_MAP = {
    "青": "blue",
    "赤い": "red",
    "赤": "red",
    "銀": "silver",
    "黒": "black",
    "白": "white",
    "金": "gold",
    "茶": "brown",
    "桃": "pink",
    "緑": "green",
    "紫": "purple",
}


def _drop_conflicts(
    text: str,
    identity_lock: dict[str, Any],
    *,
    negative: bool = False,
) -> str:
    """Lock と矛盾する髪色・目色の句を下位テキストから除く。"""
    if not text:
        return ""
    kept: list[str] = []
    hair = str(identity_lock.get("hair_color") or "").lower()
    eyes = str(identity_lock.get("eye_color") or "").lower()
    hairstyle = str(identity_lock.get("hairstyle") or "").lower()
    body = str(identity_lock.get("body") or "").lower()
    accessories = identity_lock.get("accessories") or []
    accessory_text = " ".join(str(item).lower() for item in accessories if str(item).strip())
    for raw in text.split(","):
        item = raw.strip()
        if not item:
            continue
        lowered = item.lower()
        normalized = _normalize_color_phrase(lowered)
        hair_hit = any(hint in lowered or hint in item for hint in _HAIR_HINTS)
        eye_hit = any(hint in lowered or hint in item for hint in _EYE_HINTS)
        # 髪色 Lock があるとき、別色の hair 句は採用しない。
        if hair and hair_hit and _conflicts_with_lock(normalized, hair, _HAIR_COLORS):
            continue
        # 目色 Lock があるとき、別色の eye 句は採用しない。
        if eyes and eye_hit and _conflicts_with_lock(normalized, eyes, _EYE_COLORS):
            continue
        # negative では Lock 自体を打ち消す句を残さない。
        if negative and hair and hair_hit and hair in normalized:
            continue
        if negative and eyes and eye_hit and eyes in normalized:
            continue
        outfit = str(identity_lock.get("outfit") or "").lower()
        accessory_items = [
            str(entry).lower().strip()
            for entry in accessories
            if str(entry).strip()
        ]
        # negative では Lock 自体を打ち消す衣装・髪型・体型・アクセサリ句を残さない。
        if negative and outfit and _phrase_matches_outfit(lowered, outfit):
            continue
        if negative and hairstyle and _hairstyle_matches(lowered, hairstyle):
            continue
        if negative and body and body in lowered:
            continue
        if negative and accessory_items and any(entry in lowered for entry in accessory_items):
            continue
        # 衣装 Lock と違う服の句は採用しない。トークン1語の重なりでは残さない。
        if outfit and any(hint in lowered for hint in _OUTFIT_HINTS):
            if not _phrase_matches_outfit(lowered, outfit):
                continue
        # 髪型 Lock と違う髪型句は採用しない。
        if hairstyle and any(hint in lowered or hint in item for hint in _HAIRSTYLE_HINTS):
            if not _hairstyle_matches(lowered, hairstyle) and not _hairstyle_matches(item, hairstyle):
                continue
        # 体型 Lock と違う body 句は採用しない。
        if body and any(hint in lowered for hint in _BODY_HINTS):
            if body not in lowered:
                continue
        # アクセサリ Lock があるとき、別物や否定句は採用しない。
        if accessory_text and _looks_like_accessory(lowered, accessory_items):
            if _negates_accessory(lowered, accessory_items) or not any(
                entry in lowered for entry in accessory_items
            ):
                continue
        kept.append(item)
    return ", ".join(kept)


def _normalize_color_phrase(phrase: str) -> str:
    """日本語の色語を英語色名へ寄せる。"""
    normalized = phrase
    for ja, en in _JA_COLOR_MAP.items():
        if ja in phrase:
            normalized = f"{normalized} {en}"
    return normalized


def _conflicts_with_lock(phrase: str, locked: str, colors: tuple[str, ...]) -> bool:
    """Lock と矛盾する色指定かを返す。"""
    phrase_colors = [color for color in colors if color in phrase]
    # リスト外の色語も、hair / eyes の直前にあれば色として扱う。
    phrase_colors.extend(_unknown_feature_colors(phrase))
    # 色語が無ければ矛盾とはみなさない。
    if not phrase_colors:
        return False
    # Lock に含まれない色があれば矛盾。
    return any(color not in locked for color in phrase_colors)


def _unknown_feature_colors(phrase: str) -> list[str]:
    """既知リストに無い色語を、髪・目の直前から拾う。"""
    found: list[str] = []
    for match in re.finditer(r"\b([a-z]+)\s+(hair|eyes?)\b", phrase):
        word = match.group(1)
        # 髪型語や冠詞は色ではない。
        if word in _NON_COLOR_WORDS:
            continue
        found.append(word)
    return found


def _phrase_matches_outfit(phrase: str, outfit: str) -> bool:
    """衣装句が Lock の衣装全体と一致するかを返す。"""
    # 完全な衣装句を含む場合だけ同一衣装とみなす。
    if outfit and outfit in phrase:
        return True
    return False


def _hairstyle_matches(phrase: str, hairstyle: str) -> bool:
    """髪型句が Lock と同じ髪型グループかを返す。"""
    lowered = phrase.lower()
    locked = hairstyle.lower()
    if locked and locked in lowered:
        return True
    for group in _HAIRSTYLE_GROUPS:
        # Lock と句が同じ別名グループなら一致とみなす。
        if any(alias in locked for alias in group) and any(alias in lowered for alias in group):
            return True
    return False


def _looks_like_accessory(phrase: str, accessory_items: list[str]) -> bool:
    """アクセサリらしい句かを返す。"""
    if any(hint in phrase for hint in _ACCESSORY_HINTS):
        return True
    return any(item in phrase for item in accessory_items)


def _negates_accessory(phrase: str, accessory_items: list[str]) -> bool:
    """Lock のアクセサリを否定する句かを返す。"""
    if not any(item in phrase for item in accessory_items):
        return False
    # no earrings のように否定している句は矛盾として落とす。
    return bool(re.search(r"\b(no|without|not)\b", phrase)) or phrase.startswith("no ")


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
