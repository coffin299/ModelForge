"""独立 Python 環境の 3D Worker を起動する共通処理。"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from modelforge.errors import ProviderError

# 実行中 Worker。キャンセル時にプロセスを止める。
_ACTIVE_WORKERS: dict[str, subprocess.Popen[str]] = {}


def worker_python(env_name: str) -> str | None:
    """環境変数で指定された Worker Python を返す。"""
    value = os.environ.get(env_name, "").strip()
    return value or None


def run_worker(
    python_exe: str,
    module_or_script: list[str],
    payload: dict[str, Any] | None = None,
    timeout_seconds: int = 30,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """シェルを使わず Worker を起動する。"""
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    command = [python_exe, *module_or_script]
    return subprocess.run(
        command,
        input=None if payload is None else json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
        env=env,
    )


def run_worker_job(
    job_id: str,
    python_exe: str,
    module_or_script: list[str],
    payload: dict[str, Any] | None = None,
    timeout_seconds: int = 30,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """キャンセル可能な Worker を起動する。"""
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    command = [python_exe, *module_or_script]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    _ACTIVE_WORKERS[job_id] = process
    try:
        stdout, stderr = process.communicate(
            None if payload is None else json.dumps(payload),
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        process.kill()
        stdout, stderr = process.communicate()
        raise TimeoutError(str(exc)) from exc
    finally:
        _ACTIVE_WORKERS.pop(job_id, None)
    return subprocess.CompletedProcess(command, process.returncode or 0, stdout, stderr)


def cancel_worker(job_id: str) -> bool:
    """実行中 Worker があれば停止する。"""
    process = _ACTIVE_WORKERS.get(job_id)
    if process is None:
        return False
    process.kill()
    return True


def require_worker_python(env_name: str, label: str) -> str:
    """Worker Python が無ければ明確に失敗する。"""
    python_exe = worker_python(env_name)
    if not python_exe:
        raise ProviderError(
            f"{label} の独立環境が未設定です。{env_name} を指定してください。"
        )
    if not Path(python_exe).is_file():
        raise ProviderError(f"{label} の Python が見つかりません: {python_exe}")
    return python_exe
