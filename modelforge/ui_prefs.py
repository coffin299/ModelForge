"""UI で選んだモデルパスの保存。モデル本体は動かさない。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from modelforge.config import AppConfig
from modelforge.errors import StorageError
from modelforge.storage import resolve_user_path

# 画像モデルとして受け付ける拡張子。GGUF は LLM 側で扱う。
IMAGE_MODEL_SUFFIXES = {".safetensors", ".ckpt", ".pt", ".pth", ".bin"}
# LLM として受け付ける拡張子。
LLM_MODEL_SUFFIXES = {".gguf"}
# 保存するパス・名前の上限。極端に長い値は拒否する。
MAX_PREF_LENGTH = 512


def prefs_path(config: AppConfig) -> Path:
    """選択中モデルパスの保存先。"""
    # runtime に置き、モデルディレクトリとは分ける。
    return config.storage.runtime / "ui_prefs.json"


def load_ui_prefs(config: AppConfig) -> dict[str, str]:
    """保存済みのモデルパスを返す。無ければ空文字。"""
    path = prefs_path(config)
    empty = {"checkpoint_path": "", "vae_path": "", "llm_model_path": ""}
    # ファイルが無ければ未選択として扱う。
    if not path.is_file():
        return empty
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return empty
    if not isinstance(data, dict):
        return empty
    loaded = {
        "checkpoint_path": str(data.get("checkpoint_path") or ""),
        "vae_path": str(data.get("vae_path") or ""),
        "llm_model_path": str(data.get("llm_model_path") or ""),
    }
    # 削除済みの保存値は空へ落とし、後続の部分更新を止めない。
    return {
        "checkpoint_path": _drop_missing_saved_path(
            loaded["checkpoint_path"],
            config,
            IMAGE_MODEL_SUFFIXES,
        ),
        "vae_path": _drop_missing_saved_path(
            loaded["vae_path"],
            config,
            IMAGE_MODEL_SUFFIXES,
        ),
        "llm_model_path": _drop_missing_saved_path(
            loaded["llm_model_path"],
            config,
            LLM_MODEL_SUFFIXES,
        ),
    }


def save_ui_prefs(config: AppConfig, payload: dict[str, Any]) -> dict[str, str]:
    """選択中モデルパスを保存する。空文字は未選択。"""
    current = load_ui_prefs(config)
    cleaned = {
        "checkpoint_path": _value_for_save(
            payload,
            "checkpoint_path",
            current["checkpoint_path"],
            config,
            IMAGE_MODEL_SUFFIXES,
        ),
        "vae_path": _value_for_save(
            payload,
            "vae_path",
            current["vae_path"],
            config,
            IMAGE_MODEL_SUFFIXES,
        ),
        "llm_model_path": _value_for_save(
            payload,
            "llm_model_path",
            current["llm_model_path"],
            config,
            LLM_MODEL_SUFFIXES,
        ),
    }
    path = prefs_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")
    return cleaned


def looks_like_filesystem_path(value: str | None) -> bool:
    """名前指定ではなくファイルパスかを判定する。"""
    text = str(value or "").strip()
    if not text:
        return False
    path = Path(text)
    # 絶対パス、または区切りを含む指定をパスとして扱う。
    return path.is_absolute() or "/" in text or "\\" in text


def resolve_model_file(
    value: str,
    config: AppConfig,
    suffixes: set[str],
) -> Path:
    """モデルファイルを許可ルート内で解決する。"""
    resolved = resolve_user_path(value, config)
    allowed = {
        config.storage.models.resolve(),
        config.storage.loras.resolve(),
        config.storage.llm.resolve(),
    }
    # 画像・LoRA・LLM 以外の許可ルートはモデル置き場にしない。
    if not any(resolved == root or root in resolved.parents for root in allowed):
        raise StorageError(f"モデル保存先の外です: {resolved}")
    if resolved.suffix.lower() not in suffixes:
        raise StorageError(f"未対応のモデル拡張子です: {resolved.suffix}")
    if not resolved.is_file():
        raise StorageError(f"モデルファイルがありません: {resolved}")
    return resolved


def provider_model_name(value: str | None, provider_id: str) -> str | None:
    """Forge / ComfyUI にはファイル名、それ以外には元の指定を渡す。"""
    text = str(value or "").strip()
    if not text:
        return None
    # 外部 UI はファイル名でモデルを識別することが多い。
    if provider_id in {"forge", "comfyui"} and looks_like_filesystem_path(text):
        return Path(text).name
    return text


def _value_for_save(
    payload: dict[str, Any],
    key: str,
    current: str,
    config: AppConfig,
    suffixes: set[str],
) -> str:
    """指定された項目だけ再検証し、未指定は既存値を残す。"""
    # 未指定項目は、陳腐化していても再検証しない。
    if key not in payload:
        return current
    return _clean_saved_path(payload.get(key), config, suffixes)


def _drop_missing_saved_path(
    value: str,
    config: AppConfig,
    suffixes: set[str],
) -> str:
    """保存済みパスが消えていれば空へ落とす。"""
    text = str(value or "").strip()
    if not text:
        return ""
    # 名前指定はファイル実在を要求しない。
    if not looks_like_filesystem_path(text):
        return text
    try:
        return str(resolve_model_file(text, config, suffixes))
    except StorageError:
        # 削除済みモデルで生成や部分更新を止めない。
        return ""


def _clean_saved_path(value: Any, config: AppConfig, suffixes: set[str]) -> str:
    """保存前に空文字か実在パス、または検証済みの名前へ揃える。"""
    text = str(value or "").strip()
    if not text:
        return ""
    # 長すぎる指定は保存しない。
    if len(text) > MAX_PREF_LENGTH:
        raise StorageError(f"モデル指定が長すぎます: {MAX_PREF_LENGTH} 文字までです。")
    # パス指定は実在と拡張子を確認してから残す。
    if looks_like_filesystem_path(text):
        return str(resolve_model_file(text, config, suffixes))
    suffix = Path(text).suffix.lower()
    # LLM の名前指定は .gguf だけ残す。
    if suffixes == LLM_MODEL_SUFFIXES and suffix not in LLM_MODEL_SUFFIXES:
        raise StorageError("LLM モデル名は .gguf で終わる必要があります。")
    # 画像の名前指定は対応拡張子だけ残す。
    if suffixes == IMAGE_MODEL_SUFFIXES and suffix and suffix not in IMAGE_MODEL_SUFFIXES:
        raise StorageError(f"未対応のモデル拡張子です: {suffix}")
    return text
