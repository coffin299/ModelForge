"""GUI から扱う環境変数の許可リストと .env 保存。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from modelforge.auth import get_hf_token
from modelforge.config import AppConfig
from modelforge.errors import ConfigError

# GUI で編集できるキー。秘密値は応答へ出さない。
ENV_FIELDS: tuple[dict[str, Any], ...] = (
    {
        "key": "HF_TOKEN",
        "label": "Hugging Face Token",
        "secret": True,
        "first_launch": True,
        "restart_required": False,
        "help": "gated モデル取得に使います。値は画面へ再表示しません。",
    },
    {
        "key": "HUGGINGFACE_HUB_TOKEN",
        "label": "Hugging Face Hub Token",
        "secret": True,
        "first_launch": False,
        "restart_required": False,
        "help": "HF_TOKEN が無いときの代替です。",
    },
    {
        "key": "MODELFORGE_BLENDER_PATH",
        "label": "Blender 実行ファイル",
        "secret": False,
        "first_launch": True,
        "restart_required": False,
        "help": "未設定なら一般的な場所を探します。自動インストールはしません。",
    },
    {
        "key": "MODELFORGE_FORGE_URL",
        "label": "Forge URL",
        "secret": False,
        "first_launch": True,
        "restart_required": False,
        "help": "起動済み Forge の URL です。",
    },
    {
        "key": "MODELFORGE_COMFYUI_URL",
        "label": "ComfyUI URL",
        "secret": False,
        "first_launch": True,
        "restart_required": False,
        "help": "起動済み ComfyUI の URL です。",
    },
    {
        "key": "MODELFORGE_LLM_BASE_URL",
        "label": "LLM Base URL",
        "secret": False,
        "first_launch": True,
        "restart_required": False,
        "help": "起動済み llama.cpp の OpenAI 互換 URL です。",
    },
    {
        "key": "MODELFORGE_FORGE_API_KEY",
        "label": "Forge API Key",
        "secret": True,
        "first_launch": False,
        "restart_required": False,
        "help": "Forge に認証がある場合だけ使います。",
    },
    {
        "key": "MODELFORGE_LLM_API_KEY",
        "label": "LLM API Key",
        "secret": True,
        "first_launch": False,
        "restart_required": False,
        "help": "llama.cpp に認証がある場合だけ使います。",
    },
    {
        "key": "MODELFORGE_CLOUD_API_KEY",
        "label": "Cloud API Key",
        "secret": True,
        "first_launch": False,
        "restart_required": False,
        "help": "クラウド画像 Provider 用です。",
    },
    {
        "key": "MODELFORGE_LORA_TRAINER",
        "label": "LoRA Trainer",
        "secret": False,
        "first_launch": False,
        "restart_required": False,
        "help": "外部学習 Worker のパスです。未設定なら Mock 以外の学習は失敗します。",
    },
    {
        "key": "MODELFORGE_HUNYUAN3D_PYTHON",
        "label": "Hunyuan3D Python",
        "secret": False,
        "first_launch": False,
        "restart_required": False,
        "help": "Hunyuan3D Worker 用の独立 Python です。本体環境は変えません。",
    },
    {
        "key": "MODELFORGE_HUNYUAN3D_ROOT",
        "label": "Hunyuan3D Root",
        "secret": False,
        "first_launch": False,
        "restart_required": False,
        "help": "Hunyuan3D のソースまたは実行ルートです。",
    },
    {
        "key": "MODELFORGE_SF3D_PYTHON",
        "label": "SF3D Python",
        "secret": False,
        "first_launch": False,
        "restart_required": False,
        "help": "Stable Fast 3D Worker 用の独立 Python です。",
    },
    {
        "key": "MODELFORGE_SF3D_ROOT",
        "label": "SF3D Root",
        "secret": False,
        "first_launch": False,
        "restart_required": False,
        "help": "Stable Fast 3D の実行ルートです。",
    },
    {
        "key": "MODELFORGE_LLM_UNLOAD_URL",
        "label": "LLM Unload URL",
        "secret": False,
        "first_launch": False,
        "restart_required": False,
        "help": "llama.cpp の unload URL です。サーバプロセスは止めません。",
    },
    {
        "key": "MODELFORGE_API_TOKEN",
        "label": "API Token",
        "secret": True,
        "first_launch": False,
        "restart_required": True,
        "help": "ループバック以外で待ち受けるときに使います。反映には再起動が必要です。",
    },
)

_FIELD_MAP = {item["key"]: item for item in ENV_FIELDS}


def env_file_path(config: AppConfig) -> Path:
    """GUI が読み書きする .env の場所。"""
    override = os.environ.get("MODELFORGE_ENV_FILE", "").strip()
    # テスト用の差し替えがある場合だけ、そのパスを使う。
    if override:
        return Path(override)
    # 通常はリポジトリ直下の .env。Git には含めない。
    return config.root / ".env"


def _read_env_map(path: Path) -> dict[str, str]:
    """既存 .env から KEY=VALUE だけを読む。"""
    values: dict[str, str] = {}
    # ファイルが無ければ空として扱う。
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        # 空行とコメントは対象外。
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        # 空キーは捨てる。
        if not key:
            continue
        values[key] = value.strip().strip('"').strip("'")
    return values


def _current_value(key: str, file_values: dict[str, str]) -> str:
    """プロセス環境を優先し、無ければ .env の値を使う。"""
    live = os.environ.get(key, "").strip()
    # 起動後に GUI 保存した値もここで拾う。
    if live:
        return live
    return str(file_values.get(key) or "").strip()


def public_env_status(config: AppConfig) -> dict[str, Any]:
    """UI 向けに設定有無だけを返す。秘密値は含めない。"""
    path = env_file_path(config)
    file_values = _read_env_map(path)
    fields = []
    for spec in ENV_FIELDS:
        current = _current_value(spec["key"], file_values)
        item = {
            "key": spec["key"],
            "label": spec["label"],
            "secret": spec["secret"],
            "first_launch": spec["first_launch"],
            "restart_required": spec["restart_required"],
            "help": spec["help"],
            "set": bool(current),
            # 秘密値は返さず、非秘密だけ現在値を出す。
            "value": "" if spec["secret"] else current,
        }
        fields.append(item)
    return {
        "path": str(path),
        "exists": path.is_file(),
        "hf_token_set": bool(get_hf_token()),
        "fields": fields,
    }


def _validate_value(key: str, value: str) -> str:
    """改行や制御文字を拒否し、前後空白を除く。"""
    text = str(value).strip()
    # 改行があると .env の行が壊れる。
    if any(char in text for char in ("\n", "\r", "\0")):
        raise ConfigError(f"{key} に改行は使えません。")
    return text


def _format_assignment(key: str, value: str) -> str:
    """空白を含む値は引用して 1 行にする。"""
    # 空白が無ければそのまま書く。
    if value and any(char.isspace() for char in value):
        escaped = value.replace('"', '\\"')
        return f'{key}="{escaped}"'
    return f"{key}={value}"


def save_env_settings(
    config: AppConfig,
    values: dict[str, Any] | None = None,
    clear: list[str] | None = None,
) -> dict[str, Any]:
    """許可キーだけを .env へ書き、同じプロセスの環境変数も更新する。"""
    incoming = dict(values or {})
    clear_keys = [str(item) for item in (clear or [])]
    updates: dict[str, str] = {}
    for key in list(incoming) + clear_keys:
        # 許可リスト外は拒否し、任意の環境変数を増やさない。
        if key not in _FIELD_MAP:
            raise ConfigError(f"GUI から変更できない環境変数です: {key}")
    for key in clear_keys:
        updates[key] = ""
    for key, raw in incoming.items():
        # 消去指定があるキーは空で上書きする。
        if key in updates:
            continue
        text = _validate_value(key, "" if raw is None else str(raw))
        spec = _FIELD_MAP[key]
        # 秘密欄の空送信は、既存値を消さない。
        if spec["secret"] and not text:
            continue
        updates[key] = text
    if not updates:
        return public_env_status(config)
    path = env_file_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    original = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    seen: set[str] = set()
    rewritten: list[str] = []
    for raw_line in original:
        stripped = raw_line.strip()
        # コメントと空行はそのまま残す。
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            rewritten.append(raw_line)
            continue
        key = stripped.split("=", 1)[0].strip()
        # 更新対象だけ差し替え、他キーは維持する。
        if key in updates:
            rewritten.append(_format_assignment(key, updates[key]))
            seen.add(key)
        else:
            rewritten.append(raw_line)
    for key, value in updates.items():
        # 既存ファイルに無いキーは末尾へ足す。
        if key not in seen:
            rewritten.append(_format_assignment(key, value))
    payload = "\n".join(rewritten).rstrip() + "\n"
    temp_path = path.with_name(path.name + ".tmp")
    # 途中失敗で既存 .env を壊さない。
    temp_path.write_text(payload, encoding="utf-8")
    temp_path.replace(path)
    for key, value in updates.items():
        # 保存直後からダウンロードや Provider 接続へ反映する。
        if value:
            os.environ[key] = value
        else:
            os.environ.pop(key, None)
    return public_env_status(config)
