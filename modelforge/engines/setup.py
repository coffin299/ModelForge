"""ローカル推論エンジンの状態確認と、同意付き導入。"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import tarfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import requests

from modelforge.config import AppConfig
from modelforge.download.http import download_http
from modelforge.engines.guards import (
    LLAMA_ASSET_PREFIX,
    MAX_ASSET_BYTES,
    parse_sha256_digest,
    validate_download_url,
    validate_release_tag,
    verify_file_digest,
)
from modelforge.engines.guards import assert_isolated_python as _assert_isolated_python
from modelforge.engines.install_control import (
    InstallAborted,
    InstallStopUnconfirmed,
    check_abort,
    install_running,
    install_session,
    isolated_env,
    run_step,
)
from modelforge.engines.llama_runtime import diffusers_python, engine_paths, get_llama_runtime
from modelforge.errors import ConfigError, DownloadError
from modelforge.gpu.manager import GpuResourceManager

# llama.cpp の GitHub API。バイナリは nightly タグ側にある。
_LLAMA_LATEST = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
_LLAMA_TAG = "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{tag}"
# latest 本文の "**Nightly build:** b1234" からタグ部分を取る。
_NIGHTLY_PATTERN = re.compile(r"Nightly build:[*\s]*([^\s*]+)")
# 独立環境へ入れる版を固定する。torch 以外は diffusers-lock.txt で推移的依存まで固定する。
_TORCH_PIN = "torch==2.6.0"
_TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu124"
_PYPI_INDEX = "https://pypi.org/simple"
_LOCK_FILE = Path(__file__).with_name("diffusers-lock.txt")
# 導入済み内容の指紋。一致すれば作り直さない。
_LOCK_MARKER = "modelforge-lock.sha256"
# 状態確認の import が固まっても API を止めない。
_IMPORT_TIMEOUT_SECONDS = 60
# 状態確認の結果を使い回す秒数。
_IMPORT_CACHE_SECONDS = 300
_IMPORT_CACHE: dict[str, tuple[float, bool]] = {}
_IMPORT_CACHE_LOCK = threading.Lock()
# 導入は同時に 1 件だけ。
_INSTALL_LOCK = threading.Lock()


def engine_status(config: AppConfig, *, refresh: bool = False) -> dict[str, Any]:
    """ローカル LLM / 画像エンジンの有無を返す。"""
    runtime = get_llama_runtime()
    llama = runtime.discover_executable(config)
    python = diffusers_python(config)
    installing = install_running()
    return {
        "llama_server": str(llama) if llama else None,
        "llama_ready": llama is not None,
        "llama_running": runtime.is_running(),
        "diffusers_python": str(python) if python else None,
        # 導入中は venv を掴まないよう、確認を実行しない。
        "diffusers_ready": False if installing else _cached_importable(python, refresh),
        "install_running": installing,
        "gpu": GpuResourceManager().snapshot().available,
    }


def _cached_importable(python: Path | None, refresh: bool) -> bool:
    """import 確認を使い回し、同時の問い合わせは 1 回の実行にまとめる。"""
    if python is None:
        return False
    requested = time.monotonic()
    # 待っている間に他の呼び出しが確認し終えたら、その結果を使う。
    with _IMPORT_CACHE_LOCK:
        cached = _IMPORT_CACHE.get(str(python))
        if cached is not None:
            checked_at, ready = cached
            recent = requested - checked_at < _IMPORT_CACHE_SECONDS
            if checked_at > requested or (recent and not refresh):
                return ready
        ready = _diffusers_importable(python)
        _IMPORT_CACHE[str(python)] = (time.monotonic(), ready)
        return ready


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
    # 並行導入は同じファイルや venv を壊すので、後から来た方を断る。
    if not _INSTALL_LOCK.acquire(blocking=False):
        raise ConfigError("ローカル推論エンジンの導入が既に実行中です。")
    try:
        result: dict[str, Any] = {"llama": None, "diffusers": None}
        with install_session():
            try:
                if llama:
                    result["llama"] = _install_llama(config)
                if diffusers:
                    check_abort()
                    result["diffusers"] = _install_diffusers(config)
            except InstallStopUnconfirmed:
                raise
            except InstallAborted as exc:
                # 先に完了した分は残るので、実態をそのまま伝える。
                done = " llama.cpp の更新は完了しています。" if result["llama"] else ""
                raise InstallAborted(
                    f"{exc} 途中の変更は元に戻しました。{done}"
                ) from exc
            finally:
                # 次の状態確認は実測し直す。
                _IMPORT_CACHE.clear()
        result["status"] = engine_status(config)
        return result
    finally:
        _INSTALL_LOCK.release()


def _install_llama(config: AppConfig) -> dict[str, Any]:
    """公式 nightly の Windows / Linux バイナリを検証して runtime へ展開する。"""
    # 実行中のバイナリは差し替えない。
    if get_llama_runtime().has_managed_process():
        raise ConfigError(
            "llama-server が起動中です。先に VRAM から外してから導入してください。"
        )
    paths = engine_paths(config)
    dest_dir = paths["llama"]
    staging = dest_dir.with_name(dest_dir.name + ".staging")
    previous = dest_dir.with_name(dest_dir.name + ".previous")
    # 前回の中断で退避だけ残っていれば戻し、作業途中は捨てる。
    if previous.is_dir() and not dest_dir.exists():
        previous.rename(dest_dir)
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    try:
        tag, assets = _resolve_llama_assets()
        archives: list[Path] = []
        # 全資産を取得・検証してから展開する。
        for asset in assets:
            archive = staging / asset["name"]
            download_http(
                asset["url"],
                archive,
                timeout_seconds=config.download.timeout_seconds,
                retries=config.download.retries,
                partial_suffix=config.download.partial_suffix,
                validate_url=validate_download_url,
                max_bytes=asset["size"],
                check_abort=check_abort,
            )
            verify_file_digest(archive, asset["sha256"], asset["size"])
            archives.append(archive)
        for archive in archives:
            check_abort()
            _extract_archive(archive, staging)
        # 実行ファイルが無い配布物で、既存の版を置き換えない。
        if not any(staging.rglob("llama-server*")):
            raise DownloadError("llama-server を展開後に見つけられませんでした。")
        check_abort()
        _swap_directory(staging, dest_dir, previous)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    found = get_llama_runtime().discover_executable(config)
    if found is None:
        raise DownloadError("llama-server を展開後に見つけられませんでした。")
    return {
        "tag": tag,
        "asset": assets[0]["name"],
        "sha256": {asset["name"]: asset["sha256"] for asset in assets},
        "executable": str(found),
    }


def _swap_directory(staging: Path, dest_dir: Path, previous: Path) -> None:
    """検証済みの新しい版へ入れ替える。失敗したら旧版を戻す。"""
    shutil.rmtree(previous, ignore_errors=True)
    if dest_dir.exists():
        dest_dir.rename(previous)
    try:
        staging.rename(dest_dir)
    except OSError:
        # 入れ替えに失敗したら、旧版を元の場所へ戻す。
        if previous.exists():
            previous.rename(dest_dir)
        raise
    shutil.rmtree(previous, ignore_errors=True)


def _install_diffusers(config: AppConfig) -> dict[str, Any]:
    """本体とは別の venv を作り、torch / diffusers だけを入れる。"""
    paths = engine_paths(config)
    venv_dir = paths["diffusers_venv"]
    override = os.environ.get("MODELFORGE_DIFFUSERS_PYTHON", "").strip()
    python = diffusers_python(config)
    # 利用者が指定した既存環境は変更せず、使えるかだけ確認する。
    if override:
        # 壊れた指定や本体環境は、倒さず失敗する。
        if python is None:
            raise ConfigError(
                "指定された Diffusers Python が見つからないか、本体環境を指しています。"
            )
        if not _diffusers_importable(python):
            raise ConfigError(
                "指定された環境には ModelForge から導入しません。"
                " torch と diffusers を利用者側で入れてください。"
            )
        return {"python": str(python), "modified": False}
    backup = venv_dir.with_name(venv_dir.name + ".backup")
    _recover_venv(venv_dir, backup)
    gpu = GpuResourceManager().snapshot().available
    # NVIDIA があるときだけ CUDA wheel を使う。本体 .venv には入れない。
    torch_index = _TORCH_CUDA_INDEX if gpu else _PYPI_INDEX
    fingerprint = _lock_fingerprint(torch_index)
    python = diffusers_python(config)
    # 同じ固定内容で導入済みなら、何も変更しない。
    if (
        python is not None
        and _read_marker(venv_dir) == fingerprint
        and _diffusers_importable(python)
    ):
        return {"python": str(python), "cuda_wheel": gpu, "modified": False}
    # 既存の環境は退避し、失敗やキャンセルでは元の状態へ戻す。
    if venv_dir.exists():
        venv_dir.rename(backup)
    try:
        python = _build_venv(config, venv_dir, torch_index)
    except InstallStopUnconfirmed:
        # 動いているかもしれないので消さない。次の導入時に復元する。
        raise
    except BaseException:
        _restore_venv(venv_dir, backup)
        raise
    # 次回は作り直さないよう、導入内容を残す。
    if venv_dir.is_dir():
        (venv_dir / _LOCK_MARKER).write_text(fingerprint, encoding="utf-8")
    shutil.rmtree(backup, ignore_errors=True)
    return {"python": str(python), "cuda_wheel": gpu, "modified": True}


def _build_venv(config: AppConfig, venv_dir: Path, torch_index: str) -> Path:
    """venv を作り、固定した依存だけを入れて確認する。"""
    python = diffusers_python(config)
    if python is None:
        creator = _host_python()
        command = [creator, "-m", "venv", str(venv_dir)]
        # Windows の py ランチャは 3.11 を明示する。
        if creator == "py":
            command = ["py", "-3.11", "-m", "venv", str(venv_dir)]
        code, stdout, stderr = run_step(command, isolated_env())
        if code != 0:
            raise ConfigError(
                "Diffusers 用の独立環境を作れませんでした: " + (stderr or stdout)
            )
        python = diffusers_python(config)
    if python is None:
        raise ConfigError("Diffusers 用 Python が見つかりません。")
    _assert_isolated_python(config, python)
    # -I と --isolated で、環境変数や設定ファイルによる取得元の差し替えを防ぐ。
    pip = [
        str(python), "-I", "-B", "-m", "pip", "--isolated", "install",
        # ロックに無い依存は入れず、setup.py を実行する sdist も使わない。
        "--no-deps", "--only-binary=:all:",
    ]
    _run_pip(pip + [_TORCH_PIN, "--index-url", torch_index])
    _run_pip(pip + ["--index-url", _PYPI_INDEX, f"--requirement={_LOCK_FILE}"])
    # ロックに漏れがあれば pip check で失敗させる。
    if venv_dir.is_dir():
        code, stdout, stderr = run_step(
            [str(python), "-I", "-B", "-m", "pip", "--isolated", "check"],
            isolated_env(),
        )
        if code != 0:
            raise ConfigError("固定した依存に不足があります: " + (stdout or stderr))
    if not _diffusers_importable(python):
        raise ConfigError("Diffusers Worker の依存関係を確認できませんでした。")
    return python


def _lock_fingerprint(torch_index: str) -> str:
    """固定内容と torch の取得元から指紋を作る。"""
    digest = hashlib.sha256(_LOCK_FILE.read_bytes())
    digest.update(f"{_TORCH_PIN}|{torch_index}".encode("utf-8"))
    return digest.hexdigest()


def _read_marker(venv_dir: Path) -> str:
    """導入済みの指紋を読む。無ければ空。"""
    try:
        return (venv_dir / _LOCK_MARKER).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _recover_venv(venv_dir: Path, backup: Path) -> None:
    """前回の導入が途中で終わっていれば、退避した環境へ戻す。"""
    if not backup.is_dir():
        return
    # 指紋がある新しい環境は完成しているので、古い退避を捨てる。
    if _read_marker(venv_dir):
        shutil.rmtree(backup, ignore_errors=True)
        return
    _restore_venv(venv_dir, backup)


def _restore_venv(venv_dir: Path, backup: Path) -> None:
    """作りかけの環境を消し、退避した環境があれば戻す。"""
    shutil.rmtree(venv_dir, ignore_errors=True)
    if not backup.is_dir():
        return
    # 作りかけを消し切れない場合は、退避を残して知らせる。
    if venv_dir.exists():
        raise ConfigError(
            f"作りかけの環境を削除できません。{venv_dir} を閉じてから再実行してください。"
        )
    backup.rename(venv_dir)


def _diffusers_importable(python: Path | None) -> bool:
    """独立 Python で torch と diffusers が読めるかを返す。"""
    if python is None:
        return False
    env = os.environ.copy()
    # 確認実行でも pycache を作らない。
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        completed = subprocess.run(
            [str(python), "-c", "import diffusers, torch"],
            capture_output=True,
            text=True,
            check=False,
            env=env,
            timeout=_IMPORT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0


def _resolve_llama_assets() -> tuple[str, list[dict[str, Any]]]:
    """実行環境に合う nightly 資産を、検証情報付きで返す。"""
    latest = _github_json(_LLAMA_LATEST)
    tag = _nightly_tag(latest)
    release = _github_json(_LLAMA_TAG.format(tag=tag))
    # 要求したタグ以外の応答は使わない。
    if release.get("tag_name") != tag:
        raise DownloadError("llama.cpp の配布情報のタグが一致しません。")
    items = {
        str(item.get("name")): item
        for item in release.get("assets") or []
        if isinstance(item, dict)
    }
    wanted = _wanted_llama_asset_name(tag)
    names = [wanted]
    # CUDA ビルドはランタイム DLL が別 zip のことがある。
    if "cuda" in wanted:
        extra = f"cudart-llama-bin-{wanted.split('bin-', 1)[-1]}"
        if extra in items:
            names.append(extra)
    return tag, [_checked_asset(tag, name, items.get(name)) for name in names]


def _checked_asset(tag: str, name: str, item: dict[str, Any] | None) -> dict[str, Any]:
    """取得元、サイズ、digest がそろった資産だけを返す。"""
    if item is None:
        raise DownloadError(f"llama.cpp の資産が見つかりません: {name}")
    url = str(item.get("browser_download_url") or "")
    validate_download_url(url)
    # 同じホストでも別リポジトリや別タグの資産は使わない。
    if url != f"{LLAMA_ASSET_PREFIX}{tag}/{name}":
        raise DownloadError(f"llama.cpp の配布元と一致しない URL です: {name}")
    size = item.get("size")
    if not isinstance(size, int) or not 0 < size <= MAX_ASSET_BYTES:
        raise DownloadError(f"配布資産のサイズが不正か上限超過です: {name}")
    return {
        "name": name,
        "url": url,
        "size": size,
        "sha256": parse_sha256_digest(item.get("digest")),
    }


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
    match = _NIGHTLY_PATTERN.search(str(latest.get("body") or ""))
    if match is None:
        raise DownloadError("llama.cpp の nightly タグを取得できませんでした。")
    # URL とファイル名に埋め込むので、形式外は拒否する。
    return validate_release_tag(match.group(1))


def _github_json(url: str) -> dict[str, Any]:
    """GitHub API の JSON を読む。リダイレクトは追わない。"""
    validate_download_url(url)
    try:
        response = requests.get(
            url,
            headers={"Accept": "application/vnd.github+json"},
            timeout=30,
            allow_redirects=False,
        )
        response.raise_for_status()
        if response.status_code != 200:
            raise DownloadError(
                f"llama.cpp の配布情報を取得できません: HTTP {response.status_code}"
            )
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
    # キャンセルと全体の期限を見ながら、取得元を固定した環境で実行する。
    code, stdout, stderr = run_step(actual, isolated_env())
    if code != 0:
        raise ConfigError("依存関係の導入に失敗しました: " + (stderr or stdout))
