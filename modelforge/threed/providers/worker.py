"""独立 Python 環境の 3D Worker を起動する共通処理。"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from modelforge.errors import ProviderError
from modelforge.procutil import (
    attach_process_group,
    drain_process,
    kill_process_tree,
    process_group_kwargs,
    process_group_stopped,
    request_cancel,
    wait_process,
)

# 実行中 Worker。キャンセル時にプロセスを止める。
_ACTIVE_WORKERS: dict[str, subprocess.Popen[str]] = {}
# 終了待ちの Worker。GPU ロック解放前に死亡確認する。
_RECENT_WORKERS: list[subprocess.Popen[str]] = []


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
    cancel_event: threading.Event | None = None,
) -> subprocess.CompletedProcess[str]:
    """キャンセル可能な Worker を起動する。"""
    # 起動前にキャンセルされていれば、プロセスを作らない。
    if cancel_event is not None and cancel_event.is_set():
        raise ProviderError("Worker はキャンセルされました。")
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    command = [python_exe, *module_or_script]
    # 子プロセスごと止められるよう、独立グループで起動する。
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        **process_group_kwargs(),
    )
    # 親死亡後も子を止められるよう、起動直後にグループ ID を残す。
    attach_process_group(process)
    # 停止確認のために、どのジョブの Worker かを残す。
    process._mf_job_id = job_id  # type: ignore[attr-defined]
    _ACTIVE_WORKERS[job_id] = process
    _RECENT_WORKERS.append(process)
    try:
        stdout, stderr = wait_process(
            process,
            timeout_seconds,
            cancelled=lambda: bool(getattr(process, "_mf_cancelled", False))
            or (cancel_event is not None and cancel_event.is_set()),
            stdin_text=None if payload is None else json.dumps(payload),
        )
    except TimeoutError as exc:
        # 制限時間超過後もパイプを閉じてから返す。
        kill_process_tree(process)
        drain_process(process)
        raise TimeoutError(str(exc)) from exc
    except InterruptedError as exc:
        raise ProviderError(str(exc)) from exc
    finally:
        _ACTIVE_WORKERS.pop(job_id, None)
    return subprocess.CompletedProcess(command, process.returncode or 0, stdout, stderr)


def cancel_worker(job_id: str) -> bool:
    """実行中 Worker があればプロセスグループごと停止する。"""
    process = _ACTIVE_WORKERS.get(job_id)
    if process is None:
        return False
    # 待機側と communicate が衝突しないよう、停止依頼だけ行う。
    return request_cancel(process)


def worker_process_state(job_id: str) -> str:
    """ジョブの Worker が none / running / stopped のどれかを返す。"""
    processes = [
        process
        for process in list(_ACTIVE_WORKERS.values()) + list(_RECENT_WORKERS)
        if getattr(process, "_mf_job_id", None) == job_id
    ]
    # まだ起動していないか、停止確認後に一覧から外れた。
    if not processes:
        return "none"
    if all(process_group_stopped(process) for process in processes):
        return "stopped"
    return "running"


def wait_for_workers(timeout_seconds: float = 8) -> bool:
    """起動済み Worker がすべて止まるまで待つ。残っていれば False。"""
    deadline = time.time() + max(0.1, float(timeout_seconds))
    while time.time() < deadline:
        alive = [
            process
            for process in list(_ACTIVE_WORKERS.values()) + list(_RECENT_WORKERS)
            if not process_group_stopped(process)
        ]
        if not alive:
            _RECENT_WORKERS.clear()
            return True
        time.sleep(0.05)
    return not any(
        not process_group_stopped(process)
        for process in list(_ACTIVE_WORKERS.values()) + list(_RECENT_WORKERS)
    )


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
