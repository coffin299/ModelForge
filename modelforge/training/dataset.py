"""学習用データセットの構築と検証。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from modelforge.config import AppConfig
from modelforge.db.store import Database, new_id, utc_now
from modelforge.errors import StorageError, TrainingError
from modelforge.storage import ALLOWED_IMAGE_SUFFIXES, resolve_user_path, sha256_file


class DatasetBuilder:
    """画像の重複・破損・解像度を確認してデータセットを作る。"""

    def __init__(self, db: Database, config: AppConfig) -> None:
        self.db = db
        self.config = config

    def build(
        self,
        image_paths: list[str],
        character_id: str | None = None,
        captions: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        dataset_id = new_id("dataset")
        dataset_dir = self.config.storage.datasets / dataset_id
        dataset_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "dataset_id": dataset_id,
            "accepted": [],
            "warnings": [],
            "duplicates": [],
        }
        seen_hashes: dict[str, str] = {}
        captions = captions or {}
        for raw_path in image_paths:
            path = resolve_user_path(raw_path, self.config)
            warning = _inspect_image(path)
            if warning:
                report["warnings"].append({"path": str(path), "warning": warning})
                if warning.startswith("破損") or warning.startswith("未対応"):
                    continue
            digest = sha256_file(path)
            if digest in seen_hashes:
                report["duplicates"].append(str(path))
                continue
            seen_hashes[digest] = str(path)
            target = dataset_dir / path.name
            # 元ファイルは移動せず、データセット側へコピーする。
            shutil.copy2(path, target)
            caption = captions.get(str(path), captions.get(path.name, ""))
            (dataset_dir / f"{path.stem}.txt").write_text(caption, encoding="utf-8")
            report["accepted"].append(str(target))
        if not report["accepted"]:
            raise TrainingError("学習に使える画像がありません。")
        (dataset_dir / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.db.execute(
            """
            INSERT INTO lora_training_datasets (
                dataset_id, character_id, dataset_path, report_json, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                dataset_id,
                character_id,
                str(dataset_dir),
                json.dumps(report, ensure_ascii=False),
                utc_now(),
            ),
        )
        return report


def _inspect_image(path: Path) -> str | None:
    if path.suffix.lower() not in ALLOWED_IMAGE_SUFFIXES:
        return "未対応の画像形式です。"
    if not path.is_file():
        return "ファイルがありません。"
    data = path.read_bytes()
    if path.suffix.lower() == ".png" and not data.startswith(b"\x89PNG"):
        return "破損した PNG です。"
    if len(data) < 24:
        return "破損または小さすぎる画像です。"
    if path.suffix.lower() == ".png":
        width = int.from_bytes(data[16:20], "big")
        height = int.from_bytes(data[20:24], "big")
        if width < 512 or height < 512:
            return "解像度が 512 未満のため学習に不向きな可能性があります。"
        ratio = width / height if height else 0
        if ratio < 0.5 or ratio > 2.0:
            return "アスペクト比が極端です。"
    return None
