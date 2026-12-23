"""GUI から扱う環境変数の許可リストと .env 保存。"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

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
        "help": "外部 llama.cpp の unload URL です。自分で起動したサーバはプロセス停止で外します。",
    },
    {
        "key": "MODELFORGE_LLAMA_SERVER",
        "label": "llama-server 実行ファイル",
        "secret": False,
        "first_launch": False,
        "restart_required": False,
        "help": "ローカル LLM 用の llama-server です。未設定なら runtime/engines を探します。",
    },
    {
        "key": "MODELFORGE_DIFFUSERS_PYTHON",
        "label": "Diffusers Python",
        "secret": False,
        "first_launch": False,
        "restart_required": False,
        "help": "画像推論 Worker 用の独立 Python です。本体環境は変えません。",
    },
    {
        "key": "MODELFORGE_API_TOKEN",
        "label": "API Token",
        "secret": True,
        "first_launch": False,
        "restart_required": False,
        "help": "保存後すぐに API 認証へ反映します。消去には現在のトークンが必要です。",
    },
)

# 実行ファイルや Worker ルート。無検証の任意パスは受けない。
_PATH_RULES: dict[str, dict[str, Any]] = {
    "MODELFORGE_BLENDER_PATH": {
        "kind": "file",
        "names": {"blender", "blender.exe"},
        "suffixes": {".exe"},
    },
    "MODELFORGE_LORA_TRAINER": {
        "kind": "file",
        "names": set(),
        "suffixes": {".py", ".exe", ".bat", ".cmd"},
    },
    "MODELFORGE_HUNYUAN3D_PYTHON": {
        "kind": "file",
        "names": {"python", "python.exe", "python3", "python3.exe", "python3.11", "python3.11.exe"},
        "suffixes": {".exe"},
    },
    "MODELFORGE_SF3D_PYTHON": {
        "kind": "file",
        "names": {"python", "python.exe", "python3", "python3.exe", "python3.11", "python3.11.exe"},
        "suffixes": {".exe"},
    },
    "MODELFORGE_DIFFUSERS_PYTHON": {
        "kind": "file",
        "names": {"python", "python.exe", "python3", "python3.exe", "python3.11", "python3.11.exe"},
        "suffixes": {".exe"},
    },
    "MODELFORGE_LLAMA_SERVER": {
        "kind": "file",
        "names": {"llama-server", "llama-server.exe"},
        "suffixes": {".exe"},
    },
    "MODELFORGE_HUNYUAN3D_ROOT": {"kind": "dir"},
    "MODELFORGE_SF3D_ROOT": {"kind": "dir"},
}
_URL_KEYS = {
    "MODELFORGE_FORGE_URL",
    "MODELFORGE_COMFYUI_URL",
    "MODELFORGE_LLM_BASE_URL",
    "MODELFORGE_LLM_UNLOAD_URL",
}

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
            "value": "" if spec["secret"] else _public_value(spec["key"], current),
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
    # 実行パス系は実在と拡張子を確認する。
    if text and key in _PATH_RULES:
        _validate_path_value(key, text)
    # URL 系は保存前に scheme / host / port を確認する。
    if text and key in _URL_KEYS:
        _validate_url_value(key, text)
    return text


def _validate_url_value(key: str, value: str) -> None:
    """http(s) URL として解釈でき、ポートが範囲内かを確認する。"""
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError as exc:
        raise ConfigError(f"{key} の URL が不正です。") from exc
    # 接続先として使うので http/https 以外は受けない。
    if parsed.scheme not in {"http", "https"}:
        raise ConfigError(f"{key} は http または https の URL にしてください。")
    if not parsed.hostname:
        raise ConfigError(f"{key} にホスト名がありません。")
    # ポート省略は許可し、指定時だけ範囲を見る。
    if port is not None and not (1 <= int(port) <= 65535):
        raise ConfigError(f"{key} のポートが不正です。")


def _validate_path_value(key: str, value: str) -> None:
    """実行ファイルや Worker ルートが安全に使える実体かを確認する。"""
    path = Path(value)
    rule = _PATH_RULES[key]
    # 相対パスや存在しないパスは後段実行に使わない。
    if not path.is_absolute():
        raise ConfigError(f"{key} は絶対パスで指定してください。")
    resolved = path.resolve()
    if rule.get("kind") == "dir":
        # Worker ルートは実在ディレクトリだけを許可する。
        if not resolved.is_dir():
            raise ConfigError(f"{key} のディレクトリが見つかりません。")
        return
    # 実行ファイルは実在する通常ファイルに限る。
    if not resolved.is_file():
        raise ConfigError(f"{key} の実行ファイルが見つかりません。")
    name = resolved.name.lower()
    suffix = resolved.suffix.lower()
    allowed_names = {item.lower() for item in rule.get("names") or set()}
    allowed_suffixes = {item.lower() for item in rule.get("suffixes") or set()}
    # 名前制限があるキーは、その名前以外の .exe も拒否する。
    if allowed_names:
        if name in allowed_names:
            return
        raise ConfigError(f"{key} に使えない実行ファイルです。")
    # 学習 Worker は名前が一定でないので、許可拡張子だけを見る。
    if allowed_suffixes and suffix in allowed_suffixes:
        return
    raise ConfigError(f"{key} に使えない実行ファイルです。")


def _public_value(key: str, value: str) -> str:
    """画面へ返す非秘密値。URL の資格情報は伏せる。"""
    # URL 以外はそのまま返す。
    if key not in _URL_KEYS or not value:
        return value
    return mask_url_credentials(value)


def _is_masked_url_resubmit(key: str, text: str, file_values: dict[str, str]) -> bool:
    """送信値が既存 URL のマスク表示と同じなら True。"""
    current = _current_value(key, file_values)
    if not current:
        return False
    masked = mask_url_credentials(current)
    # マスク結果と一致する再保存だけを既存値保持にする。
    return bool(masked) and text == masked


def mask_url_credentials(value: str) -> str:
    """URL に埋め込まれた user:pass を伏せる。"""
    try:
        parsed = urlsplit(value)
    except ValueError:
        return value
    # 資格情報が無ければ原文を返す。
    if parsed.username is None and parsed.password is None:
        return value
    host = parsed.hostname or ""
    # IPv6 は角括弧を戻す。
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    user = parsed.username or ""
    auth = f"{user}:***" if user or parsed.password else ""
    netloc = f"{auth}@{host}" if auth else host
    if parsed.port:
        netloc = f"{netloc}:{parsed.port}"
    return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))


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
    path = env_file_path(config)
    file_values = _read_env_map(path)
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
        # 画面のマスク済み URL が再送されたら、既存の資格情報を残す。
        if key in _URL_KEYS and text and _is_masked_url_resubmit(key, text, file_values):
            continue
        updates[key] = text
    if not updates:
        return public_env_status(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 既存 .env が symlink ならリンク先を書き換えない。
    if path.exists() and path.is_symlink():
        raise ConfigError(".env がシンボリックリンクのため保存できません。")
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
    _atomic_write_env(path, payload)
    for key, value in updates.items():
        # 保存直後からダウンロードや Provider 接続へ反映する。
        if value:
            os.environ[key] = value
        else:
            os.environ.pop(key, None)
    return public_env_status(config)


def current_api_token() -> str:
    """今このプロセスで有効な API トークンを返す。"""
    return os.environ.get("MODELFORGE_API_TOKEN", "").strip()


def _atomic_write_env(path: Path, payload: str) -> None:
    """symlink を踏まず、所有者だけが読める .env へ原子的に書く。"""
    fd = -1
    temp_path: Path | None = None
    try:
        # 固定名 .env.tmp だと既存 symlink を辿るので、一時名を毎回作る。
        fd, raw_temp = tempfile.mkstemp(
            prefix=".env.",
            suffix=".tmp",
            dir=str(path.parent),
        )
        temp_path = Path(raw_temp)
        # 作成直後に symlink なら書き込まない。
        if temp_path.is_symlink():
            raise ConfigError(".env の一時ファイルがシンボリックリンクです。")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = -1
            handle.write(payload)
        # 置換前に .env 本体が差し替わっていないか再確認する。
        if path.exists() and path.is_symlink():
            raise ConfigError(".env がシンボリックリンクのため保存できません。")
        temp_path.replace(path)
        temp_path = None
        try:
            # 秘密値を含むので所有者以外の読取を外す。Windows では効果が限定的。
            os.chmod(path, 0o600)
        except OSError:
            pass
    finally:
        if fd >= 0:
            os.close(fd)
        # 失敗時の一時ファイルは残さない。
        if temp_path is not None and temp_path.exists() and not temp_path.is_symlink():
            temp_path.unlink(missing_ok=True)
