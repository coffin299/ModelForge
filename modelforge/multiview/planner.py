"""初期 6 ビューの計画。"""

from __future__ import annotations

from typing import Any

# view_prompt はプロンプトの先頭へ入れる向きの指定、view_negative は避けたい向き。
# 左右はキャラクター自身の側面を写すので、左側面では画面の左を向く。
DEFAULT_VIEWS = (
    {
        "view_id": "front",
        "camera_angle": "front",
        "pose": "standing",
        "framing": "full body",
        "background": "simple",
        "character_visibility": "full",
        "required_features": ["face", "outfit"],
        "view_prompt": "front view, facing viewer, looking at viewer",
        "view_negative": "from behind, from side",
    },
    {
        "view_id": "front_three_quarter",
        "camera_angle": "front three-quarter",
        "pose": "standing",
        "framing": "full body",
        "background": "simple",
        "character_visibility": "full",
        "required_features": ["face", "outfit"],
        "view_prompt": "three-quarter view, body slightly turned",
        "view_negative": "from behind, profile",
    },
    {
        "view_id": "left_side",
        "camera_angle": "left side",
        "pose": "standing",
        "framing": "full body",
        "background": "simple",
        "character_visibility": "full",
        "required_features": ["silhouette", "outfit"],
        "view_prompt": "from side, side view, profile, facing left",
        "view_negative": "front view, from behind, looking at viewer",
    },
    {
        "view_id": "right_side",
        "camera_angle": "right side",
        "pose": "standing",
        "framing": "full body",
        "background": "simple",
        "character_visibility": "full",
        "required_features": ["silhouette", "outfit"],
        "view_prompt": "from side, side view, profile, facing right",
        "view_negative": "front view, from behind, looking at viewer",
        # モデルは向きの左右を守れないことが多いので、左側面の反転でも作れる。
        "mirror_of": "left_side",
    },
    {
        "view_id": "back",
        "camera_angle": "back",
        "pose": "standing",
        "framing": "full body",
        "background": "simple",
        "character_visibility": "full",
        "required_features": ["hair", "outfit"],
        "view_prompt": "from behind, back view, facing away",
        "view_negative": "front view, looking at viewer, face, eyes",
    },
    {
        "view_id": "face_closeup",
        "camera_angle": "front",
        "pose": "neutral",
        "framing": "face close-up",
        "background": "simple",
        "character_visibility": "face",
        "required_features": ["eyes", "hair"],
        "view_prompt": "face close-up, portrait, looking at viewer",
        "view_negative": "",
    },
)


class ViewPlanner:
    """既定ビュー計画を返す。"""

    def plan(self) -> list[dict[str, Any]]:
        return [dict(item) for item in DEFAULT_VIEWS]
