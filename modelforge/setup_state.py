"""初回起動状態とレジストリモデルの配置確認。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from modelforge.config import AppConfig, remap_destination
from modelforge.registry import ModelEntry, files_for_variant, load_registry


def setup_path(config: AppConfig) -> Path:
    """初回セットアップ完了フラグの保存先。"""
    # runtime 配下に置き、モデル本体とは分ける。
    return config.storage.runtime / "setup.json"


def load_setup(config: AppConfig) -> dict[str, Any]:
    """セットアップ状態を読む。無ければ未完了とする。"""
    path = setup_path(config)
    # ファイルが無ければ初回起動として扱う。
    if not path.is_file():
        return {"completed": False, "skipped_download": False}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"completed": False, "skipped_download": False}
    # 辞書以外は壊れた状態として未完了にする。
    if not isinstance(data, dict):
        return {"completed": False, "skipped_download": False}
    return {
        "completed": bool(data.get("completed")),
        "skipped_download": bool(data.get("skipped_download")),
    }


def save_setup(config: AppConfig, payload: dict[str, Any]) -> dict[str, Any]:
    """セットアップ状態を保存する。"""
    path = setup_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = {
        "completed": bool(payload.get("completed")),
        "skipped_download": bool(payload.get("skipped_download")),
    }
    path.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")
    return cleaned


def model_presence(model: ModelEntry, config: AppConfig) -> dict[str, Any]:
    """必須ファイルが揃っているかを返す。中身のハッシュ検証はしない。"""
    files = files_for_variant(model, None)
    present = []
    missing = []
    for spec in files:
        destination = remap_destination(spec.destination, config)
        item = {
            "filename": spec.filename,
            "path": str(destination),
            "exists": destination.is_file(),
        }
        if destination.is_file():
            present.append(item)
        elif spec.required:
            missing.append(item)
    return {
        "ready": not missing,
        "present": present,
        "missing": missing,
    }


def registry_payload(config: AppConfig) -> list[dict[str, Any]]:
    """UI 向けにレジストリと配置状態を返す。"""
    models = load_registry(config.registry_path)
    items = []
    for model in models:
        presence = model_presence(model, config)
        items.append(
            {
                "id": model.id,
                "name": model.name,
                "category": model.category,
                "description": model.description.strip(),
                "enabled": model.enabled,
                "status": model.status,
                "gated": model.download.gated,
                "authentication_required": model.download.authentication_required,
                # 画面から gated モデルページへ誘導するため、公式 URL を渡す。
                "url": str(model.source.get("url") or ""),
                "license": {
                    "identifier": model.license.identifier,
                    "name": model.license.name,
                    "url": model.license.url,
                    "commercial_use": model.license.commercial_use,
                    "notes": list(model.license.notes),
                    "territory_excludes": list(model.license.territory_excludes),
                },
                "requirements": model.requirements,
                "ready": presence["ready"],
                "missing": presence["missing"],
            }
        )
    return items
