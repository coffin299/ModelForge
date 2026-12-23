"""保存先とダウンロード設定の読込。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from modelforge.errors import ConfigError
from modelforge.paths import env_or_default, find_repo_root, resolve_path

# 設定が無いときの Provider。
_DEFAULT_IMAGE_PROVIDER = "diffusers"
_DEFAULT_THREED_PROVIDER = "hunyuan3d-2mv"


@dataclass(frozen=True)
class StorageConfig:
    """モデル、出力、キャッシュ、ランタイムの保存先。"""

    models: Path
    outputs: Path
    cache: Path
    runtime: Path
    data: Path
    loras: Path
    llm: Path
    characters: Path
    generated: Path
    datasets: Path


@dataclass(frozen=True)
class DownloadConfig:
    """ダウンロード再試行と一時ファイルの設定。"""

    retries: int
    timeout_seconds: int
    partial_suffix: str


@dataclass(frozen=True)
class ImageRuntimeConfig:
    """画像生成ランタイムの設定。"""

    default_provider: str
    gpu_mode: str
    allow_unknown_vram: bool
    eject_after_use: bool
    vram_settle_ms: int
    required_free_mb: int | None
    llm_required_free_mb: int | None
    providers_path: Path
    system_prompt_path: Path
    enhance_mode: str
    auto_negative: bool
    json_repair_attempts: int
    llm_base_url: str
    llm_model_name: str
    llm_model_path: str | None
    llm_timeout_seconds: int
    llm_context_size: int
    db_path: Path


@dataclass(frozen=True)
class ThreeDRuntimeConfig:
    """3D 生成と Blender 連携の設定。"""

    default_provider: str
    default_model: str
    providers_path: Path
    blender_executable: str | None


@dataclass(frozen=True)
class AppConfig:
    """アプリケーション全体の設定。"""

    root: Path
    storage: StorageConfig
    download: DownloadConfig
    registry_path: Path
    env_name: str
    debug: bool
    image: ImageRuntimeConfig
    threed: ThreeDRuntimeConfig


def _read_yaml(path: Path) -> dict[str, Any]:
    """YAML ファイルを辞書として読み込む。"""
    # 設定ファイルが無ければ明確に失敗させる。
    if not path.is_file():
        raise ConfigError(f"設定ファイルが見つかりません: {path}")
    # UTF-8 で開き、安全なローダだけを使う。
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    # 空ファイルや配列は設定として扱わない。
    if not isinstance(data, dict):
        raise ConfigError(f"設定ファイルの形式が不正です: {path}")
    return data


def load_dotenv_if_present(root: Path) -> None:
    """ルートの .env があれば未設定の環境変数だけ補う。"""
    env_path = root / ".env"
    # .env が無ければ何もしない。
    if not env_path.is_file():
        return
    # 1 行ずつ KEY=VALUE を読む。コメントと空行は飛ばす。
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        # 空行とコメント行は無視する。
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        # 既にプロセス環境にある値は上書きしない。
        if key and key not in os.environ:
            os.environ[key] = value


def load_config(root: Path | None = None) -> AppConfig:
    """既定設定と環境変数から実行時設定を組み立てる。"""
    # ルート未指定なら registry の位置から推定する。
    repo_root = find_repo_root(root)
    # .env は任意。存在すれば環境変数を補完する。
    load_dotenv_if_present(repo_root)

    # 設定ファイルパスも環境変数で差し替え可能にする。
    config_path = resolve_path(
        env_or_default("MODELFORGE_CONFIG", "./configs/default.yaml"),
        repo_root,
    )
    raw = _read_yaml(config_path)
    storage_raw = raw.get("storage") or {}
    download_raw = raw.get("download") or {}

    # 保存先は環境変数を優先し、無ければ YAML の値を使う。
    storage = StorageConfig(
        models=resolve_path(
            env_or_default(
                "MODELFORGE_MODEL_DIR",
                str(storage_raw.get("models", "./models")),
            ),
            repo_root,
        ),
        outputs=resolve_path(
            env_or_default(
                "MODELFORGE_OUTPUT_DIR",
                str(storage_raw.get("outputs", "./outputs")),
            ),
            repo_root,
        ),
        cache=resolve_path(
            env_or_default(
                "MODELFORGE_CACHE_DIR",
                str(storage_raw.get("cache", "./cache")),
            ),
            repo_root,
        ),
        runtime=resolve_path(
            env_or_default(
                "MODELFORGE_RUNTIME_DIR",
                str(storage_raw.get("runtime", "./runtime")),
            ),
            repo_root,
        ),
        data=resolve_path(
            env_or_default(
                "MODELFORGE_DATA_DIR",
                str(storage_raw.get("data", "./data")),
            ),
            repo_root,
        ),
        loras=resolve_path(
            env_or_default(
                "MODELFORGE_LORA_DIR",
                str(storage_raw.get("loras", "./loras")),
            ),
            repo_root,
        ),
        llm=resolve_path(
            env_or_default(
                "MODELFORGE_LLM_DIR",
                str(storage_raw.get("llm", "./llm")),
            ),
            repo_root,
        ),
        characters=resolve_path(
            str(storage_raw.get("characters", "./data/characters")),
            repo_root,
        ),
        generated=resolve_path(
            env_or_default(
                "MODELFORGE_GENERATED_DIR",
                str(storage_raw.get("generated", "./generated")),
            ),
            repo_root,
        ),
        datasets=resolve_path(
            str(storage_raw.get("datasets", "./data/datasets")),
            repo_root,
        ),
    )
    # 再試行回数などは不正値なら設定エラーにする。
    retries = int(download_raw.get("retries", 3))
    timeout_seconds = int(download_raw.get("timeout_seconds", 60))
    partial_suffix = str(download_raw.get("partial_suffix", ".part"))
    if retries < 1 or timeout_seconds < 1 or not partial_suffix:
        raise ConfigError("download 設定の値が不正です。")

    registry_path = resolve_path(
        env_or_default(
            "MODELFORGE_REGISTRY",
            "./configs/models/registry.yaml",
        ),
        repo_root,
    )
    debug_text = env_or_default("MODELFORGE_DEBUG", "false").lower()
    image_raw = raw.get("image") or {}
    llm_raw = raw.get("llm") or {}
    prompt_raw = raw.get("prompt") or {}
    # 既定は Character Sheet Planner の v2。
    prompt_version = str(prompt_raw.get("system_prompt_version", "v2"))
    # 0 は llama.cpp の既定（モデル最大長）に任せる。
    llm_context_size = int(llm_raw.get("context_size", 16384))
    if llm_context_size < 0:
        raise ConfigError("llm.context_size は 0 以上にしてください。")
    image = ImageRuntimeConfig(
        default_provider=_current_provider(
            env_or_default(
                "MODELFORGE_IMAGE_PROVIDER",
                str(image_raw.get("default_provider", _DEFAULT_IMAGE_PROVIDER)),
            ),
            _DEFAULT_IMAGE_PROVIDER,
        ),
        gpu_mode=str(image_raw.get("gpu_mode", "sequential")),
        allow_unknown_vram=bool(image_raw.get("allow_unknown_vram", True)),
        # 低 VRAM 向け。使用後にモデルを外して次を載せる。
        eject_after_use=bool(image_raw.get("eject_after_use", True)),
        vram_settle_ms=int(image_raw.get("vram_settle_ms", 500)),
        required_free_mb=_optional_mb(image_raw.get("required_free_mb", 256)),
        llm_required_free_mb=_optional_mb(llm_raw.get("required_free_mb", 256)),
        providers_path=resolve_path("./configs/image_providers.yaml", repo_root),
        system_prompt_path=resolve_path(
            f"./configs/prompts/enhance_{prompt_version}.txt",
            repo_root,
        ),
        enhance_mode=str(prompt_raw.get("default_enhance_mode", "balanced")),
        auto_negative=bool(prompt_raw.get("auto_negative", True)),
        json_repair_attempts=int(prompt_raw.get("json_repair_attempts", 2)),
        llm_base_url=env_or_default(
            "MODELFORGE_LLM_BASE_URL",
            str(llm_raw.get("base_url", "http://127.0.0.1:8080/v1")),
        ),
        llm_model_name=str(
            llm_raw.get(
                "model_name",
                "Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP",
            )
        ),
        llm_model_path=env_or_default(
            "MODELFORGE_LLM_MODEL_PATH",
            str(llm_raw.get("model_path") or ""),
        )
        or None,
        llm_timeout_seconds=int(llm_raw.get("timeout_seconds", 300)),
        llm_context_size=llm_context_size,
        db_path=(storage.runtime / "modelforge.sqlite3").resolve(),
    )
    threed_raw = raw.get("threed") or {}
    blender_raw = raw.get("blender") or {}
    blender_executable = env_or_default(
        "MODELFORGE_BLENDER_PATH",
        str(blender_raw.get("executable") or ""),
    ) or None
    threed = ThreeDRuntimeConfig(
        default_provider=_current_provider(
            env_or_default(
                "MODELFORGE_THREED_PROVIDER",
                str(threed_raw.get("default_provider", _DEFAULT_THREED_PROVIDER)),
            ),
            _DEFAULT_THREED_PROVIDER,
        ),
        default_model=str(threed_raw.get("default_model", "hunyuan3d-2mv")),
        providers_path=resolve_path("./configs/threed_providers.yaml", repo_root),
        blender_executable=blender_executable,
    )
    return AppConfig(
        root=repo_root,
        storage=storage,
        download=DownloadConfig(
            retries=retries,
            timeout_seconds=timeout_seconds,
            partial_suffix=partial_suffix,
        ),
        registry_path=registry_path,
        env_name=env_or_default("MODELFORGE_ENV", "development"),
        debug=debug_text in {"1", "true", "yes", "on"},
        image=image,
        threed=threed,
    )


def _current_provider(value: str, default: str) -> str:
    """廃止した mock が .env や YAML に残っていれば、既定 Provider に置き換える。"""
    # 古い .env.example を写した環境でも起動できるようにする。
    return default if value.strip().lower() == "mock" else value


def _optional_mb(value: Any) -> int | None:
    """空や null は下限なし、それ以外は正の MB にする。"""
    # 未設定や明示 null は VRAM 下限を課さない。
    if value in {None, "", "null"}:
        return None
    amount = int(value)
    # 0 以下は下限なしとして扱う。
    if amount <= 0:
        return None
    return amount


def remap_destination(destination: str, config: AppConfig) -> Path:
    """registry の models/ 相対保存先を実際のモデル保存先へ写す。"""
    # Windows でも扱えるよう区切りを揃える。
    normalized = destination.replace("\\", "/")
    # 既定の models/ 接頭辞は設定済みモデルディレクトリへ置き換える。
    if normalized == "models" or normalized.startswith("models/"):
        relative = normalized[len("models"):].lstrip("/")
        destination_path = (config.storage.models / relative).resolve()
    else:
        destination_path = resolve_path(normalized, config.root)
    models_root = config.storage.models.resolve()
    # 解決後の保存先がモデルディレクトリの外へ出ないことを確認する。
    if destination_path != models_root and models_root not in destination_path.parents:
        raise ConfigError(f"モデル保存先が許可範囲外です: {destination_path}")
    return destination_path
