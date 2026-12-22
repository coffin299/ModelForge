"""ビュー結果の補助検証。最終承認はユーザーが行う。"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class ViewValidator:
    """画像破損と必須項目の有無だけを機械確認する。"""

    def validate(self, image_path: str | None, view: dict[str, Any]) -> dict[str, Any]:
        warnings: list[str] = []
        if not image_path or not Path(image_path).is_file():
            warnings.append("画像が保存されていません。")
        else:
            data = Path(image_path).read_bytes()
            if Path(image_path).suffix.lower() == ".png" and not data.startswith(b"\x89PNG"):
                warnings.append("画像が破損している可能性があります。")
        return {
            "view_id": view.get("view_id"),
            "passed_auto_checks": not warnings,
            "warnings": warnings,
            "manual_approval_required": True,
            "checks": [
                "face_consistency",
                "hair",
                "eyes",
                "outfit",
                "accessories",
                "body",
                "camera_angle",
                "integrity",
            ],
        }
