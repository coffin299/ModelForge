"""初期 6 ビューの計画。"""

from __future__ import annotations

from typing import Any

DEFAULT_VIEWS = (
    {
        "view_id": "front",
        "camera_angle": "front",
        "pose": "standing",
        "framing": "full body",
        "background": "simple",
        "character_visibility": "full",
        "required_features": ["face", "outfit"],
    },
    {
        "view_id": "front_three_quarter",
        "camera_angle": "front three-quarter",
        "pose": "standing",
        "framing": "full body",
        "background": "simple",
        "character_visibility": "full",
        "required_features": ["face", "outfit"],
    },
    {
        "view_id": "left_side",
        "camera_angle": "left side",
        "pose": "standing",
        "framing": "full body",
        "background": "simple",
        "character_visibility": "full",
        "required_features": ["silhouette", "outfit"],
    },
    {
        "view_id": "right_side",
        "camera_angle": "right side",
        "pose": "standing",
        "framing": "full body",
        "background": "simple",
        "character_visibility": "full",
        "required_features": ["silhouette", "outfit"],
    },
    {
        "view_id": "back",
        "camera_angle": "back",
        "pose": "standing",
        "framing": "full body",
        "background": "simple",
        "character_visibility": "full",
        "required_features": ["hair", "outfit"],
    },
    {
        "view_id": "face_closeup",
        "camera_angle": "front",
        "pose": "neutral",
        "framing": "face close-up",
        "background": "simple",
        "character_visibility": "face",
        "required_features": ["eyes", "hair"],
    },
)


class ViewPlanner:
    """既定ビュー計画を返す。"""

    def plan(self) -> list[dict[str, Any]]:
        return [dict(item) for item in DEFAULT_VIEWS]
