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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import requests

from modelforge.config import AppConfig
from modelforge.download.http import download_http
from modelforge.engines.guards import (
    HUNYUAN_COMMIT,
    HUNYUAN_SOURCE_PREFIX,
    LLAMA_ASSET_PREFIX,
    MAX_ASSET_BYTES,
    network_route,
    parse_sha256_digest,
    validate_download_url,
    validate_release_tag,
    validate_source_url,
    verify_file_digest,
)
from modelforge.engines.guards import assert_isolated_python as _assert_isolated_python
from modelforge.engines.install_control import (
    InstallAborted,
    InstallStopUnconfirmed,
    begin_install,
    check_abort,
    end_install,
    install_running,
    isolated_env,
    run_step,
)
from modelforge.engines.llama_runtime import (
    diffusers_python,
    engine_paths,
    get_llama_runtime,
    hunyuan_python,
    hunyuan_root,
)
from modelforge.errors import ConfigError, DownloadError
from modelforge.gpu.manager import GpuResourceManager

# llama.cpp の GitHub API。バイナリは nightly タグ側にある。
_LLAMA_LATEST = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
_LLAMA_TAG = "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{tag}"
# latest 本文の "**Nightly build:** b1234" や "[b1234](URL)" からタグ部分を取る。
_NIGHTLY_PATTERN = re.compile(r"Nightly build:[*\s]*\[?([^\s*\[\]()]+)")
# 独立環境へ入れる版と SHA-256 を固定する。torch は取得元が違うので別ファイル。
_TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu124"
_PYPI_INDEX = "https://pypi.org/simple"
_TORCH_LOCK_FILE = Path(__file__).with_name("torch-lock.txt")
_LOCK_FILE = Path(__file__).with_name("diffusers-lock.txt")
_TORCHVISION_LOCK_FILE = Path(__file__).with_name("torchvision-lock.txt")
_HUNYUAN_LOCK_FILE = Path(__file__).with_name("hunyuan-lock.txt")
_HUNYUAN_SOURCE_FILE = Path(__file__).with_name("hunyuan-source.txt")
# 接続と受信の無応答を打ち切る秒数。この間はキャンセルが届かない。
_SOCKET_TIMEOUT_SECONDS = 30
# 展開爆弾を防ぐ上限。現行の llama.cpp 配布物より十分大きい。
_MAX_ARCHIVE_MEMBERS = 10_000
_MAX_EXPANDED_BYTES = 8 * 1024**3
# 導入済み内容の指紋。一致すれば作り直さない。
_LOCK_MARKER = "modelforge-lock.sha256"
# 状態確認の import が固まっても API を止めない。
_IMPORT_TIMEOUT_SECONDS = 60
# 状態確認の結果を使い回す秒数。
_IMPORT_CACHE_SECONDS = 300
# 手動更新が続いても、この秒数の間は Python を起こし直さない。
_REFRESH_MIN_SECONDS = 10
_IMPORT_CACHE: dict[str, tuple[float, bool]] = {}
# 手動更新で最後に確認した時刻。
_IMPORT_FORCED: dict[str, float] = {}
_IMPORT_CACHE_LOCK = threading.Lock()
# 導入は同時に 1 件だけ。
_INSTALL_LOCK = threading.Lock()


def engine_status(config: AppConfig, *, refresh: bool = False) -> dict[str, Any]:
    """ローカル LLM / 画像 / 3D エンジンの有無を返す。"""
    runtime = get_llama_runtime()
    llama = runtime.discover_executable(config)
    python = diffusers_python(config)
    hunyuan = hunyuan_python(config)
    installing = install_running()
    return {
        "llama_server": str(llama) if llama else None,
        "llama_ready": llama is not None,
        "llama_running": runtime.is_running(),
        "diffusers_python": str(python) if python else None,
        # 導入中は venv を掴まないよう、確認を実行しない。
        "diffusers_ready": False if installing else _cached_importable(
            python, refresh, _diffusers_importable
        ),
        # 更新を間引いたかどうかが分かるよう、確認からの経過秒も返す。
        "diffusers_check_age_seconds": None if installing else _check_age(python),
        "hunyuan_python": str(hunyuan) if hunyuan else None,
        "hunyuan_root": hunyuan_root(config) or None,
        "hunyuan_ready": False if installing else _cached_importable(
            hunyuan, refresh, lambda path: _hunyuan_importable(config, path)
        ),
        "install_running": installing,
        "gpu": GpuResourceManager().snapshot().available,
        # 同意画面へ、実際の取得経路を表示する。
        "network": network_route(),
    }


def _cached_importable(
    python: Path | None,
    refresh: bool,
    check: Callable[[Path], bool],
) -> bool:
    """import 確認を使い回し、同時の問い合わせは 1 回の実行にまとめる。"""
    if python is None:
        return False
    requested = time.monotonic()
    key = str(python)
    # 待っている間に他の呼び出しが確認し終えたら、その結果を使う。
    with _IMPORT_CACHE_LOCK:
        cached = _IMPORT_CACHE.get(key)
        if cached is not None:
            checked_at, ready = cached
            recent = requested - checked_at < _IMPORT_CACHE_SECONDS
            # 直前に手動更新していれば、連打では確認し直さない。
            forced_at = _IMPORT_FORCED.get(key, float("-inf"))
            throttled = refresh and requested - forced_at < _REFRESH_MIN_SECONDS
            if checked_at > requested or throttled or (recent and not refresh):
                return ready
        ready = check(python)
        finished = time.monotonic()
        _IMPORT_CACHE[key] = (finished, ready)
        # 手動更新の時刻を残し、次の連打を間引く。
        if refresh:
            _IMPORT_FORCED[key] = finished
        return ready


def _check_age(python: Path | None) -> int | None:
    """import 確認の結果が何秒前のものかを返す。"""
    cached = _IMPORT_CACHE.get(str(python)) if python is not None else None
    if cached is None:
        return None
    return int(time.monotonic() - cached[0])


def install_engines(
    config: AppConfig,
    *,
    consent: bool,
    llama: bool = True,
    diffusers: bool = True,
    hunyuan: bool = False,
) -> dict[str, Any]:
    """同意があるときだけ、runtime/engines へローカルエンジンを入れる。"""
    reserve_install(consent=consent)
    return run_reserved_install(
        config, llama=llama, diffusers=diffusers, hunyuan=hunyuan
    )


def reserve_install(*, consent: bool) -> None:
    """導入の受付を同期で済ませ、直後のキャンセルが必ず届くようにする。

    成功した場合は、必ず run_reserved_install を呼んで受付を解放する。
    """
    # 同意なしの取得・環境作成はしない。
    if not consent:
        raise ConfigError("ローカル推論エンジンの導入には同意が必要です。")
    # 並行導入は同じファイルや venv を壊すので、後から来た方を断る。
    if not _INSTALL_LOCK.acquire(blocking=False):
        raise ConfigError("ローカル推論エンジンの導入が既に実行中です。")
    # ここからキャンセル要求と全体の期限が有効になる。
    begin_install()


def run_reserved_install(
    config: AppConfig,
    *,
    llama: bool = True,
    diffusers: bool = True,
    hunyuan: bool = False,
) -> dict[str, Any]:
    """reserve_install 済みの導入を実行し、受付を解放する。"""
    try:
        result: dict[str, Any] = {"llama": None, "diffusers": None, "hunyuan": None}
        try:
            # 開始前に届いたキャンセルは、何も変更せずに反映する。
            check_abort()
            if llama:
                result["llama"] = _install_llama(config)
            if diffusers:
                check_abort()
                result["diffusers"] = _install_diffusers(config)
            if hunyuan:
                check_abort()
                result["hunyuan"] = _install_hunyuan(config)
        except InstallStopUnconfirmed as exc:
            if not _partial_note(result):
                raise
            raise InstallStopUnconfirmed(f"{exc}{_partial_note(result)}") from exc
        except InstallAborted as exc:
            # 先に完了した分は残るので、実態をそのまま伝える。
            raise InstallAborted(
                f"{exc} 途中の変更は元に戻しました。{_partial_note(result)}"
            ) from exc
        except Exception as exc:
            # 一部だけ更新された場合は、失敗理由と一緒に知らせる。
            if not _partial_note(result):
                raise
            raise ConfigError(f"{exc}{_partial_note(result)}") from exc
        finally:
            # 次の状態確認は実測し直す。
            _IMPORT_CACHE.clear()
            end_install()
        result["status"] = engine_status(config)
        return result
    finally:
        _INSTALL_LOCK.release()


def _partial_note(result: dict[str, Any]) -> str:
    """部分成功があれば、完了済みの内容を文章で返す。"""
    labels = {"llama": "llama.cpp", "diffusers": "Diffusers"}
    done = [label for key, label in labels.items() if result.get(key) is not None]
    if not done:
        return ""
    return f" {' と '.join(done)} の更新は完了しています（残りは未完了です）。"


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
                # 接続待ちの間はキャンセルできないので、短めに区切る。
                timeout_seconds=min(
                    config.download.timeout_seconds, _SOCKET_TIMEOUT_SECONDS
                ),
                retries=config.download.retries,
                partial_suffix=config.download.partial_suffix,
                validate_url=validate_download_url,
                max_bytes=asset["size"],
                check_abort=check_abort,
            )
            verify_file_digest(
                archive, asset["sha256"], asset["size"], check_abort
            )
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
    gpu = GpuResourceManager().snapshot().available
    # NVIDIA があるときだけ CUDA wheel を使う。本体 .venv には入れない。
    spec = _VenvSpec(
        label="Diffusers",
        locate=diffusers_python,
        torch_locks=(_TORCH_LOCK_FILE,),
        lock=_LOCK_FILE,
        importable=_diffusers_importable,
    )
    torch_index = _TORCH_CUDA_INDEX if gpu else _PYPI_INDEX
    installed = _install_locked_venv(config, venv_dir, torch_index, spec)
    return {**installed, "cuda_wheel": gpu}


@dataclass(frozen=True)
class _VenvSpec:
    """独立環境ごとの固定ファイルと確認方法。"""

    label: str
    locate: Callable[[AppConfig], Path | None]
    torch_locks: tuple[Path, ...]
    lock: Path
    importable: Callable[[Path], bool]


def _install_locked_venv(
    config: AppConfig,
    venv_dir: Path,
    torch_index: str,
    spec: _VenvSpec,
) -> dict[str, Any]:
    """固定内容が変わったときだけ、退避してから venv を作り直す。"""
    backup = venv_dir.with_name(venv_dir.name + ".backup")
    _recover_venv(venv_dir, backup)
    fingerprint = _lock_fingerprint((*spec.torch_locks, spec.lock), torch_index)
    python = spec.locate(config)
    # 同じ固定内容で導入済みなら、何も変更しない。
    if (
        python is not None
        and _read_marker(venv_dir) == fingerprint
        and spec.importable(python)
    ):
        return {"python": str(python), "modified": False}
    # 既存の環境は退避し、失敗やキャンセルでは元の状態へ戻す。
    if venv_dir.exists():
        venv_dir.rename(backup)
    try:
        python = _build_venv(config, venv_dir, torch_index, spec)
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
    return {"python": str(python), "modified": True}


def _build_venv(
    config: AppConfig,
    venv_dir: Path,
    torch_index: str,
    spec: _VenvSpec,
) -> Path:
    """venv を作り、固定した依存だけを入れて確認する。"""
    python = spec.locate(config)
    if python is None:
        creator = _host_python()
        command = [creator, "-m", "venv", str(venv_dir)]
        # Windows の py ランチャは 3.11 を明示する。
        if creator == "py":
            command = ["py", "-3.11", "-m", "venv", str(venv_dir)]
        code, stdout, stderr = run_step(command, isolated_env())
        if code != 0:
            raise ConfigError(
                f"{spec.label} 用の独立環境を作れませんでした: " + (stderr or stdout)
            )
        python = spec.locate(config)
    if python is None:
        raise ConfigError(f"{spec.label} 用 Python が見つかりません。")
    _assert_isolated_python(config, python)
    # -I と --isolated で、環境変数や設定ファイルによる取得元の差し替えを防ぐ。
    pip = [
        str(python), "-I", "-B", "-m", "pip", "--isolated", "install",
        # ロックに無い依存は入れず、setup.py を実行する sdist も使わない。
        "--no-deps", "--only-binary=:all:",
        # 固定した SHA-256 と一致しない配布物は入れない。
        "--require-hashes",
    ]
    torch_requirements = [f"--requirement={path}" for path in spec.torch_locks]
    _run_pip(pip + ["--index-url", torch_index, *torch_requirements])
    _run_pip(pip + ["--index-url", _PYPI_INDEX, f"--requirement={spec.lock}"])
    # ロックに漏れがあれば pip check で失敗させる。
    if venv_dir.is_dir():
        code, stdout, stderr = run_step(
            [str(python), "-I", "-B", "-m", "pip", "--isolated", "check"],
            isolated_env(),
        )
        if code != 0:
            raise ConfigError("固定した依存に不足があります: " + (stdout or stderr))
    if not spec.importable(python):
        raise ConfigError(f"{spec.label} Worker の依存関係を確認できませんでした。")
    # import 確認中に届いたキャンセルは、旧環境へ戻して反映する。
    check_abort()
    return python


def _lock_fingerprint(lock_files: tuple[Path, ...], torch_index: str) -> str:
    """固定内容と torch の取得元から指紋を作る。"""
    digest = hashlib.sha256()
    for path in lock_files:
        digest.update(path.read_bytes())
    digest.update(torch_index.encode("utf-8"))
    return digest.hexdigest()


def _install_hunyuan(config: AppConfig) -> dict[str, Any]:
    """固定した形状生成コードと依存を、専用の独立環境へ入れる。"""
    override = os.environ.get("MODELFORGE_HUNYUAN3D_PYTHON", "").strip()
    # 利用者が指定した環境は変更せず、使えるかだけ確認する。
    if override:
        python = Path(override)
        if not _hunyuan_importable(config, python):
            raise ConfigError(
                "指定された Hunyuan3D Python には ModelForge から導入しません。"
                " 設定画面の Hunyuan3D Python と Hunyuan3D Root を空にすると、"
                "アプリが用意します。"
            )
        return {"python": str(python), "modified": False}
    # CPU では実用にならず、公式パイプラインは CUDA 前提。
    if not GpuResourceManager().snapshot().available:
        raise ConfigError("Hunyuan3D の導入には NVIDIA GPU が必要です。")
    if platform.system().lower() not in {"windows", "linux"}:
        raise ConfigError("Hunyuan3D の導入は Windows と Linux だけに対応します。")
    source_modified = _install_hunyuan_source(config)
    spec = _VenvSpec(
        label="Hunyuan3D",
        locate=hunyuan_python,
        torch_locks=(_TORCH_LOCK_FILE, _TORCHVISION_LOCK_FILE),
        lock=_HUNYUAN_LOCK_FILE,
        importable=lambda path: _hunyuan_importable(config, path),
    )
    venv_dir = engine_paths(config)["hunyuan_venv"]
    installed = _install_locked_venv(config, venv_dir, _TORCH_CUDA_INDEX, spec)
    installed["modified"] = installed["modified"] or source_modified
    return {**installed, "root": str(engine_paths(config)["hunyuan_source"])}


def _hunyuan_manifest() -> list[tuple[str, int, str]]:
    """取得するソースの (SHA-256, サイズ, パス) を返す。"""
    lines = _HUNYUAN_SOURCE_FILE.read_text(encoding="utf-8").splitlines()
    entries = []
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        digest, size, path = line.split(" ", 2)
        entries.append((digest, int(size), path))
    return entries


def _install_hunyuan_source(config: AppConfig) -> bool:
    """固定コミットのソースを検証して置く。変更したら True。"""
    dest_dir = engine_paths(config)["hunyuan_source"]
    staging = dest_dir.with_name(dest_dir.name + ".staging")
    previous = dest_dir.with_name(dest_dir.name + ".previous")
    fingerprint = _lock_fingerprint((_HUNYUAN_SOURCE_FILE,), HUNYUAN_COMMIT)
    # 前回の中断で退避だけ残っていれば戻し、作業途中は捨てる。
    if previous.is_dir() and not dest_dir.exists():
        previous.rename(dest_dir)
    if _read_marker(dest_dir) == fingerprint:
        return False
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    try:
        for digest, size, relative in _hunyuan_manifest():
            target = staging / relative
            download_http(
                HUNYUAN_SOURCE_PREFIX + relative,
                target,
                timeout_seconds=min(
                    config.download.timeout_seconds, _SOCKET_TIMEOUT_SECONDS
                ),
                retries=config.download.retries,
                partial_suffix=config.download.partial_suffix,
                validate_url=validate_source_url,
                max_bytes=size,
                check_abort=check_abort,
            )
            verify_file_digest(target, digest, size, check_abort)
        (staging / _LOCK_MARKER).write_text(fingerprint, encoding="utf-8")
        check_abort()
        _swap_directory(staging, dest_dir, previous)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return True


def _hunyuan_importable(config: AppConfig, python: Path) -> bool:
    """指定の Python で形状生成パイプラインが読めるかを返す。"""
    if not python.is_file():
        return False
    # ソースの場所はコードに埋め込まず、引数で渡す。
    code = (
        "import sys; sys.path[:0] = [p for p in sys.argv[1:] if p]; "
        "from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline"
    )
    return _run_import_check(python, [code, hunyuan_root(config)])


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
    return _run_import_check(python, ["import diffusers, torch"])


def _run_import_check(python: Path, code_and_args: list[str]) -> bool:
    """独立 Python で確認コードを実行し、成功したかを返す。"""
    try:
        completed = subprocess.run(
            # -I と PYTHON* 除外で、外部パスのパッケージを読まない。-B は pycache 抑止。
            [str(python), "-I", "-B", "-c", *code_and_args],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            env=isolated_env(),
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
    # 問い合わせの前後でキャンセルと期限を確認する。
    check_abort()
    try:
        response = requests.get(
            url,
            headers={"Accept": "application/vnd.github+json"},
            timeout=_SOCKET_TIMEOUT_SECONDS,
            allow_redirects=False,
        )
        check_abort()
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
        members = handle.infolist()
        # 展開前に、件数と宣言上の展開サイズを確かめる。
        _check_archive_limits(len(members), sum(item.file_size for item in members))
        for info in members:
            _assert_inside(root, dest_dir, info.filename)
        handle.extractall(dest_dir, members=_abortable(members))


def _extract_tar(archive: Path, dest_dir: Path) -> None:
    """tar.gz を展開する。リンクと親参照は拒否する。"""
    dest_dir.mkdir(parents=True, exist_ok=True)
    root = dest_dir.resolve()
    with tarfile.open(archive, "r:gz") as handle:
        members: list[tarfile.TarInfo] = []
        total = 0
        # getmembers は全体を展開して読むので、1 件ずつ読み上限で打ち切る。
        for member in handle:
            check_abort()
            # シンボリックリンク経由の脱出を防ぐ。
            if member.issym() or member.islnk():
                raise DownloadError(f"不正なアーカイブリンクです: {member.name}")
            _assert_inside(root, dest_dir, member.name)
            members.append(member)
            total += member.size
            _check_archive_limits(len(members), total)
        handle.extractall(dest_dir, members=_abortable(members))


def _check_archive_limits(count: int, total_bytes: int) -> None:
    """件数か展開サイズが上限を超える配布物は展開しない。"""
    if count > _MAX_ARCHIVE_MEMBERS or total_bytes > _MAX_EXPANDED_BYTES:
        raise DownloadError(
            f"アーカイブが展開の上限を超えています: {count} 件 / {total_bytes} バイト"
        )


def _abortable(members: list[Any]) -> Iterator[Any]:
    """1 件展開するごとに、キャンセルと期限を確認する。"""
    for member in members:
        check_abort()
        yield member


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
