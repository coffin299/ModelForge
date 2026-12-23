"""ローカル推論エンジンの状態確認と、同意付き導入。"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import requests

from modelforge.config import AppConfig
from modelforge.download.http import download_http
from modelforge.engines.llama_runtime import diffusers_python, engine_paths, get_llama_runtime
from modelforge.errors import ConfigError, DownloadError
from modelforge.gpu.manager import GpuResourceManager

# llama.cpp の GitHub API。バイナリは nightly タグ側にある。
_LLAMA_LATEST = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
_LLAMA_TAG = "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{tag}"


def engine_status(config: AppConfig) -> dict[str, Any]:
    """ローカル LLM / 画像エンジンの有無を返す。"""
    runtime = get_llama_runtime()
    llama = runtime.discover_executable(config)
    python = diffusers_python(config)
    return {
        "llama_server": str(llama) if llama else None,
        "llama_ready": llama is not None,
        "llama_running": runtime.is_running(),
        "diffusers_python": str(python) if python else None,
        "diffusers_ready": _diffusers_importable(python),
        "gpu": GpuResourceManager().snapshot().available,
    }


def install_engines(
    config: AppConfig,
    *,
    consent: bool,
    llama: bool = True,
    diffusers: bool = True,
) -> dict[str, Any]:
    """同意があるときだけ、runtime/engines へローカルエンジンを入れる。"""
    # 同意なしの取得・環境作成はしない。
    if not consent:
        raise ConfigError("ローカル推論エンジンの導入には同意が必要です。")
    result: dict[str, Any] = {"llama": None, "diffusers": None}
    if llama:
        result["llama"] = _install_llama(config)
    if diffusers:
        result["diffusers"] = _install_diffusers(config)
    result["status"] = engine_status(config)
    return result


def _install_llama(config: AppConfig) -> dict[str, Any]:
    """公式 nightly の Windows / Linux バイナリを runtime へ展開する。"""
    paths = engine_paths(config)
    dest_dir = paths["llama"]
    dest_dir.mkdir(parents=True, exist_ok=True)
    tag, asset, url = _resolve_llama_asset()
    archive = dest_dir / asset
    download_http(
        url,
        archive,
        timeout_seconds=config.download.timeout_seconds,
        retries=config.download.retries,
        partial_suffix=config.download.partial_suffix,
    )
    _extract_archive(archive, dest_dir)
    # CUDA ビルドはランタイム DLL が別 zip のことがある。
    if "cuda" in asset:
        extra = _cuda_runtime_asset(tag, asset)
        if extra:
            extra_name, extra_url = extra
            extra_archive = dest_dir / extra_name
            download_http(
                extra_url,
                extra_archive,
                timeout_seconds=config.download.timeout_seconds,
                retries=config.download.retries,
                partial_suffix=config.download.partial_suffix,
            )
            _extract_archive(extra_archive, dest_dir)
    found = get_llama_runtime().discover_executable(config)
    if found is None:
        raise DownloadError("llama-server を展開後に見つけられませんでした。")
    return {"tag": tag, "asset": asset, "executable": str(found)}


def _install_diffusers(config: AppConfig) -> dict[str, Any]:
    """本体とは別の venv を作り、torch / diffusers だけを入れる。"""
    paths = engine_paths(config)
    venv_dir = paths["diffusers_venv"]
    override = os.environ.get("MODELFORGE_DIFFUSERS_PYTHON", "").strip()
    python = diffusers_python(config)
    # 明示指定が壊れているときは、本体環境へ倒さず失敗する。
    if override and python is None:
        raise ConfigError("指定された Diffusers Python が見つかりません。")
    # 既存の独立環境は作り直さず、足りない依存だけ足す。
    if python is None:
        creator = _host_python()
        command = [creator, "-m", "venv", str(venv_dir)]
        # Windows の py ランチャは 3.11 を明示する。
        if creator == "py":
            command = ["py", "-3.11", "-m", "venv", str(venv_dir)]
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            raise ConfigError(
                "Diffusers 用の独立環境を作れませんでした: "
                + (completed.stderr or completed.stdout)
            )
        python = diffusers_python(config)
    if python is None:
        raise ConfigError("Diffusers 用 Python が見つかりません。")
    _assert_isolated_python(config, python)
    gpu = GpuResourceManager().snapshot().available
    pip = [str(python), "-m", "pip", "install"]
    torch_cmd = pip + ["torch"]
    # NVIDIA があるときだけ CUDA wheel を使う。本体 .venv には入れない。
    if gpu:
        torch_cmd.extend(["--index-url", "https://download.pytorch.org/whl/cu124"])
    _run_pip(torch_cmd)
    _run_pip(pip + ["diffusers", "transformers", "accelerate", "safetensors"])
    if not _diffusers_importable(python):
        raise ConfigError("Diffusers Worker の依存関係を確認できませんでした。")
    return {"python": str(python), "cuda_wheel": gpu}


def _diffusers_importable(python: Path | None) -> bool:
    """独立 Python で torch と diffusers が読めるかを返す。"""
    if python is None:
        return False
    env = os.environ.copy()
    # 確認実行でも pycache を作らない。
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        [str(python), "-c", "import diffusers, torch"],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    return completed.returncode == 0


def _resolve_llama_asset() -> tuple[str, str, str]:
    """実行環境に合う llama.cpp nightly 資産を返す。"""
    latest = _github_json(_LLAMA_LATEST)
    tag = _nightly_tag(latest)
    release = _github_json(_LLAMA_TAG.format(tag=tag))
    wanted = _wanted_llama_asset_name(tag)
    for item in release.get("assets") or []:
        if item.get("name") == wanted:
            return tag, wanted, str(item["browser_download_url"])
    raise DownloadError(f"llama.cpp の資産が見つかりません: {wanted}")


def _cuda_runtime_asset(tag: str, llama_asset: str) -> tuple[str, str] | None:
    """CUDA ランタイム zip があれば返す。"""
    release = _github_json(_LLAMA_TAG.format(tag=tag))
    suffix = llama_asset.split("bin-", 1)[-1]
    wanted = f"cudart-llama-bin-{suffix}"
    for item in release.get("assets") or []:
        if item.get("name") == wanted:
            return wanted, str(item["browser_download_url"])
    return None


def _wanted_llama_asset_name(tag: str) -> str:
    """OS と GPU に合わせて資産名を決める。"""
    system = platform.system().lower()
    machine = platform.machine().lower()
    gpu = GpuResourceManager().snapshot().available
    if system == "windows":
        arch = "arm64" if "arm" in machine else "x64"
        if gpu and arch == "x64":
            return f"llama-{tag}-bin-win-cuda-12.4-x64.zip"
        return f"llama-{tag}-bin-win-cpu-{arch}.zip"
    if system == "darwin":
        return f"llama-{tag}-bin-macos-arm64.tar.gz"
    return f"llama-{tag}-bin-ubuntu-x64.tar.gz"


def _nightly_tag(latest: dict[str, Any]) -> str:
    """latest リリース本文から nightly タグを取る。"""
    body = str(latest.get("body") or "")
    marker = "Nightly build:"
    if marker in body:
        tag = body.split(marker, 1)[1].strip().split()[0]
        if tag:
            return tag
    raise DownloadError("llama.cpp の nightly タグを取得できませんでした。")


def _github_json(url: str) -> dict[str, Any]:
    """GitHub API の JSON を読む。"""
    try:
        response = requests.get(
            url,
            headers={"Accept": "application/vnd.github+json"},
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, json.JSONDecodeError) as exc:
        raise DownloadError(f"llama.cpp の配布情報を取得できません: {exc}") from exc
    if not isinstance(data, dict):
        raise DownloadError("llama.cpp の配布情報の形式が不正です。")
    return data


def _extract_archive(archive: Path, dest_dir: Path) -> None:
    """配布形式に合わせて展開する。"""
    name = archive.name.lower()
    # Windows は zip、Linux / macOS は tar.gz。
    if name.endswith(".zip"):
        _extract_zip(archive, dest_dir)
        return
    if name.endswith(".tar.gz") or name.endswith(".tgz"):
        _extract_tar(archive, dest_dir)
        return
    raise DownloadError(f"未対応の配布形式です: {archive.name}")


def _assert_inside(root: Path, dest_dir: Path, member_name: str) -> None:
    """展開先が runtime の外へ出ないことを確認する。"""
    target = (dest_dir / member_name).resolve()
    # 親参照で dest の外へ書かない。
    if target != root and root not in target.parents:
        raise DownloadError(f"不正なアーカイブパスです: {member_name}")


def _extract_zip(archive: Path, dest_dir: Path) -> None:
    """zip を展開する。アーカイブ内の親参照は拒否する。"""
    dest_dir.mkdir(parents=True, exist_ok=True)
    root = dest_dir.resolve()
    with zipfile.ZipFile(archive) as handle:
        for info in handle.infolist():
            _assert_inside(root, dest_dir, info.filename)
        handle.extractall(dest_dir)


def _extract_tar(archive: Path, dest_dir: Path) -> None:
    """tar.gz を展開する。リンクと親参照は拒否する。"""
    dest_dir.mkdir(parents=True, exist_ok=True)
    root = dest_dir.resolve()
    with tarfile.open(archive, "r:gz") as handle:
        for member in handle.getmembers():
            # シンボリックリンク経由の脱出を防ぐ。
            if member.issym() or member.islnk():
                raise DownloadError(f"不正なアーカイブリンクです: {member.name}")
            _assert_inside(root, dest_dir, member.name)
        handle.extractall(dest_dir)


def _assert_isolated_python(config: AppConfig, python: Path) -> None:
    """本体 Python や .venv へ torch を入れない。"""
    resolved = python.resolve()
    current = Path(sys.executable).resolve()
    # 起動中の本体インタプリタは拒否する。
    if resolved == current:
        raise ConfigError("本体 Python へ torch は入れません。")
    main_venv = (config.root / ".venv").resolve()
    # アプリ本体の .venv 配下も拒否する。
    if resolved == main_venv or main_venv in resolved.parents:
        raise ConfigError("本体 .venv へ torch は入れません。")


def _host_python() -> str:
    """独立 venv 作成に使う Python 3.11 を返す。"""
    override = os.environ.get("MODELFORGE_ENGINE_PYTHON", "").strip()
    if override:
        return override
    # Windows は py -3.11 を優先する。
    if os.name == "nt" and shutil.which("py"):
        return "py"
    return shutil.which("python3.11") or shutil.which("python") or "python"


def _run_pip(command: list[str]) -> None:
    """pip を実行し、失敗したら理由を返す。"""
    actual = list(command)
    # py ランチャのときは -3.11 を付ける。
    if actual and actual[0] == "py":
        actual = ["py", "-3.11", *actual[1:]]
    env = os.environ.copy()
    # pip 実行でも pycache を作らない。
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        actual,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    if completed.returncode != 0:
        raise ConfigError(
            "依存関係の導入に失敗しました: " + (completed.stderr or completed.stdout)
        )
