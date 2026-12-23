"""Reference Set から 3D 入力を抽出し、検査する。元画像は上書きしない。"""

from __future__ import annotations

import shutil
import struct
from pathlib import Path
from typing import Any

from modelforge.character.service import CharacterService
from modelforge.config import AppConfig
from modelforge.errors import ThreeDError
from modelforge.image.pngutil import inspect_png
from modelforge.storage import (
    resolve_user_path,
    safe_storage_id,
    sha256_file,
    validate_image_file,
)

# ModelForge の view_id を保存ファイル名へ写す。
VIEW_FILE_NAMES = {
    "front": "front.png",
    "left_side": "left.png",
    "left": "left.png",
    "right_side": "right.png",
    "right": "right.png",
    "back": "back.png",
    "front_three_quarter": "three_quarter.png",
    "three_quarter": "three_quarter.png",
    "face_closeup": "face.png",
    "face": "face.png",
}
# Hunyuan3D 公式キーへ渡してよい方向。
HUNYUAN_MAP = {
    "front": "front",
    "left": "left",
    "right": "right",
    "back": "back",
}
REQUIRED_MULTIVIEW = ("front", "left", "right", "back")


class BackgroundRemovalProvider:
    """背景除去の交換点。未接続なら何もしない。"""

    provider_id = "passthrough"

    def remove(self, source: Path, destination: Path) -> dict[str, Any]:
        """元画像を壊さず processed へ複製する。"""
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        return {
            "provider": self.provider_id,
            "removed": False,
            "detail": "背景除去モデルは未接続のため複製のみ行いました。",
        }


class ThreeDInputProcessor:
    """方向別画像の抽出、前処理、検証。"""

    def __init__(
        self,
        config: AppConfig,
        characters: CharacterService,
        background: BackgroundRemovalProvider | None = None,
    ) -> None:
        self.config = config
        self.characters = characters
        self.background = background or BackgroundRemovalProvider()

    def work_dir(self, character_id: str | None, job_id: str) -> Path:
        """入力作業ディレクトリを返す。"""
        cleaned = safe_storage_id(character_id, "character_id")
        if cleaned:
            return self.config.storage.characters / cleaned / "3d" / "inputs"
        return self.config.storage.generated / "threed" / job_id / "inputs"

    def extract_from_character(self, character_id: str, job_id: str) -> dict[str, Any]:
        """承認済み参照を優先して方向別ファイルへ複製する。"""
        refs = self.characters.list_references(character_id)
        selected: dict[str, dict[str, Any]] = {}
        for item in refs:
            view_id = str(item.get("view_id") or "")
            file_name = VIEW_FILE_NAMES.get(view_id)
            if not file_name:
                continue
            # 未承認 Reference は 3D 入力に使わない。
            if not item.get("approved"):
                continue
            key = file_name.replace(".png", "")
            current = selected.get(key)
            # 同じ方向は先に承認されたものを残す。
            if current:
                continue
            selected[key] = item
        mapping = {
            key: item["image_path"]
            for key, item in selected.items()
        }
        return self.prepare(mapping, character_id, job_id)

    def prepare(
        self,
        view_paths: dict[str, str],
        character_id: str | None,
        job_id: str,
    ) -> dict[str, Any]:
        """original と processed を分けて保存する。"""
        root = self.work_dir(character_id, job_id)
        original_dir = root / "original"
        processed_dir = root / "processed"
        original_dir.mkdir(parents=True, exist_ok=True)
        processed_dir.mkdir(parents=True, exist_ok=True)
        stored: dict[str, dict[str, str]] = {}
        approved_paths = set()
        if character_id:
            # キャラクター指定時は承認済み Reference だけを正式入力にする。
            for item in self.characters.list_references(character_id):
                if item.get("approved"):
                    approved_paths.add(str(Path(item["image_path"]).resolve()))
        for key, raw_path in view_paths.items():
            file_name = VIEW_FILE_NAMES.get(key) or f"{key}.png"
            source = resolve_user_path(raw_path, self.config)
            validate_image_file(source)
            if character_id and str(source.resolve()) not in approved_paths:
                raise ThreeDError(f"未承認の Reference は 3D 入力に使えません: {key}")
            original_path = original_dir / file_name
            processed_path = processed_dir / file_name
            # 元画像はコピーだけ行い、入力ファイル自体は変更しない。
            shutil.copy2(source, original_path)
            bg = self.background.remove(original_path, processed_path)
            stored[file_name.replace(".png", "")] = {
                "original": str(original_path),
                "processed": str(processed_path),
                "source": str(source),
                "background": bg,
            }
        report = self.validate(stored)
        report["views"] = stored
        report["root"] = str(root)
        return report

    def hunyuan_views(self, prepared: dict[str, Any]) -> dict[str, str]:
        """公式キーだけを独立ファイルとして返す。"""
        views = prepared.get("views") or {}
        mapped = {}
        for local_key, official in HUNYUAN_MAP.items():
            item = views.get(local_key)
            if item:
                mapped[official] = item["processed"]
        return mapped

    def validate(self, views: dict[str, dict[str, str]]) -> dict[str, Any]:
        """不足と破損を警告する。左右の視覚判定はしない。"""
        warnings: list[str] = []
        missing = [name for name in REQUIRED_MULTIVIEW if name not in views]
        for name in missing:
            warnings.append(f"{name} 画像がありません。")
        inspected = {}
        sizes = []
        hashes: dict[str, str] = {}
        duplicates: list[str] = []
        for name, item in views.items():
            path = Path(item["processed"])
            info = inspect_image(path)
            inspected[name] = info
            if path.is_file():
                digest = sha256_file(path)
                hashes[name] = digest
                same = [other for other, value in hashes.items() if value == digest and other != name]
                if same:
                    duplicates.append(name)
                    warnings.append(f"{name} が {', '.join(same)} と同一画像です。")
            if not info["ok"]:
                warnings.append(f"{name} 画像が壊れています。")
            if info.get("width") and info.get("height"):
                sizes.append((info["width"], info["height"]))
                if info["width"] < 64 or info["height"] < 64:
                    warnings.append(f"{name} の画像サイズが小さすぎます。")
        if len(set(sizes)) > 1:
            warnings.append("入力画像のサイズが一致していません。")
        warnings.append(
            "左右の取り違え、ポーズ差、画面内収まりは視覚モデル未接続のため未確定です。"
        )
        if "three_quarter" in views or "face" in views:
            warnings.append(
                "Three-quarter と Face Close-up は Hunyuan3D の公式入力に含まれないため渡しません。"
            )
        return {
            "ok": (
                not missing
                and not duplicates
                and all(item["ok"] for item in inspected.values())
            ),
            "missing": missing,
            "duplicates": duplicates,
            "warnings": warnings,
            "inspected": inspected,
        }


def inspect_image(path: Path) -> dict[str, Any]:
    """PNG / JPEG の破損とサイズを確認する。"""
    if not path.is_file() or path.stat().st_size < 24:
        return {"ok": False, "width": None, "height": None}
    data = path.read_bytes()
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        # 先頭 32 バイトだけでは切断 PNG を見逃す。
        return inspect_png(data)
    if data.startswith(b"\xff\xd8"):
        size = _jpeg_size(path)
        if size is None:
            return {"ok": False, "width": None, "height": None}
        return {"ok": True, "width": size[0], "height": size[1]}
    if data.startswith(b"RIFF") and b"WEBP" in path.read_bytes()[:16]:
        return {"ok": True, "width": None, "height": None}
    return {"ok": False, "width": None, "height": None}


def _jpeg_size(path: Path) -> tuple[int, int] | None:
    """JPEG の SOF から幅と高さを取る。"""
    data = path.read_bytes()
    index = 2
    while index + 9 < len(data):
        if data[index] != 0xFF:
            return None
        marker = data[index + 1]
        if marker in {0xC0, 0xC1, 0xC2}:
            height, width = struct.unpack(">HH", data[index + 5:index + 9])
            return width, height
        length = struct.unpack(">H", data[index + 2:index + 4])[0]
        index += 2 + length
    return None


def require_front(prepared: dict[str, Any]) -> str:
    """front が無ければ失敗する。"""
    views = prepared.get("views") or {}
    front = views.get("front")
    if not front:
        raise ThreeDError("Front 画像が必要です。")
    return str(front["processed"])
