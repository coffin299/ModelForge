"""キャプション生成。固定特徴と画像固有特徴を分ける。"""

from __future__ import annotations

from typing import Any


class CaptionGenerator:
    """視覚モデル未接続時はユーザー編集前提の草案だけを返す。"""

    def generate(
        self,
        identity_lock: dict[str, Any],
        image_notes: str = "",
    ) -> dict[str, Any]:
        fixed = [
            str(value)
            for value in identity_lock.values()
            if value not in (None, "", [], {})
        ]
        unique = [image_notes] if image_notes.strip() else []
        caption = ", ".join([*fixed, *unique])
        return {
            "fixed_features": fixed,
            "image_features": unique,
            "caption": caption,
            "editable": True,
            "metadata_status": "draft",
        }
