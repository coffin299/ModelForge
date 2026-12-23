"""エンジン導入のキャンセル、全体タイムアウト、子プロセス実行。"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from contextlib import contextmanager
from typing import Iterator

from modelforge.errors import ConfigError
from modelforge.procutil import (
    attach_process_group,
    process_group_kwargs,
    process_group_stopped,
    wait_process,
)

# 約 2.5GB の取得でも足りる、導入全体の上限。
INSTALL_TIMEOUT_SECONDS = 2 * 60 * 60

# 画面からのキャンセル要求。
_CANCEL = threading.Event()
# 導入の実行中だけ立てる。
_ACTIVE = threading.Event()
# 導入全体の期限（monotonic）。0 は期限なし。
_DEADLINE = 0.0


class InstallAborted(ConfigError):
    """キャンセルか時間切れで導入を中断した。"""


class InstallStopUnconfirmed(InstallAborted):
    """子プロセスの停止を確認できず、後片付けもできない。"""


def begin_install(timeout_seconds: float | None = None) -> None:
    """導入を実行中にする。これ以降のキャンセル要求は失われない。"""
    global _DEADLINE
    # 前回のキャンセル要求は持ち越さない。
    _CANCEL.clear()
    # 全体の期限を決める。
    _DEADLINE = time.monotonic() + (timeout_seconds or INSTALL_TIMEOUT_SECONDS)
    # ここからキャンセルを受け付ける。
    _ACTIVE.set()


def end_install() -> None:
    """導入の実行中状態を終える。"""
    global _DEADLINE
    # 以降のキャンセル要求は受け付けない。
    _ACTIVE.clear()
    # 期限を外す。
    _DEADLINE = 0.0
    # 導入の外で check_abort を呼んでも中断しないようにする。
    _CANCEL.clear()


@contextmanager
def install_session(timeout_seconds: float | None = None) -> Iterator[None]:
    """1 回の導入の期限とキャンセル状態を管理する。"""
    begin_install(timeout_seconds)
    try:
        yield
    finally:
        # 失敗しても実行中のまま残さない。
        end_install()


def install_running() -> bool:
    """導入が実行中かを返す。"""
    return _ACTIVE.is_set()


def request_install_cancel() -> bool:
    """実行中の導入へキャンセルを要求する。要求を受けたら True。"""
    # 実行していないのに受けたふりはしない。
    if not _ACTIVE.is_set():
        return False
    _CANCEL.set()
    return True


def check_abort() -> None:
    """キャンセルや期限切れなら中断する。"""
    if _CANCEL.is_set():
        raise InstallAborted("導入はキャンセルされました。")
    if _DEADLINE and time.monotonic() >= _DEADLINE:
        raise InstallAborted("導入が全体の制限時間を超えました。")


def run_step(command: list[str], env: dict[str, str]) -> tuple[int, str, str]:
    """venv 作成や pip を、キャンセルと期限を見ながら実行する。"""
    check_abort()
    # 期限なし（単体呼び出し）の場合も上限を掛ける。
    remaining = (
        _DEADLINE - time.monotonic() if _DEADLINE else INSTALL_TIMEOUT_SECONDS
    )
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        env=env,
        **process_group_kwargs(),
    )
    attach_process_group(process)
    try:
        stdout, stderr = wait_process(process, remaining, cancelled=_CANCEL.is_set)
    except (InterruptedError, TimeoutError) as exc:
        # 止まったと確認できない間は、中断成功として扱わない。
        if not process_group_stopped(process):
            raise InstallStopUnconfirmed(
                f"導入プロセス（PID {process.pid}）の停止を確認できません。"
                " 手動で停止してから、もう一度導入してください。"
            ) from exc
        check_abort()
        raise InstallAborted("導入が全体の制限時間を超えました。") from exc
    return int(process.returncode or 0), stdout, stderr


def isolated_env() -> dict[str, str]:
    """pip の取得元を差し替えられる環境変数と設定ファイルを外す。"""
    # PIP_* は index や証明書を、PYTHON* は import 先を変えられる。
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith(("PIP_", "PYTHON"))
    }
    # pip.ini / pip.conf を一切読ませない。
    env["PIP_CONFIG_FILE"] = os.devnull
    # 導入でも pycache を作らない。
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env
