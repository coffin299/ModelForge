"""外部 Worker の起動、待機、プロセスグループ終了。"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from typing import Any, Callable


def process_group_kwargs() -> dict[str, Any]:
    """子プロセスを独立グループで起動するための Popen 引数。"""
    # Windows は新しいプロセスグループにする。
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    # POSIX はセッションを分け、killpg できるようにする。
    return {"start_new_session": True}


def drain_process(
    process: subprocess.Popen[str],
    timeout_seconds: float = 2,
) -> tuple[str, str]:
    """パイプを読み切って communicate が残らないようにする。"""
    try:
        # 終了後でもパイプが残ると呼び出し側が止まる。
        stdout, stderr = process.communicate(timeout=timeout_seconds)
        return stdout or "", stderr or ""
    except subprocess.TimeoutExpired:
        # まだ握っている場合は強制終了して再読込する。
        kill_process_tree(process, grace_seconds=0)
        try:
            stdout, stderr = process.communicate(timeout=timeout_seconds)
            return stdout or "", stderr or ""
        except subprocess.TimeoutExpired:
            return "", ""


def kill_process_tree(
    process: subprocess.Popen[str],
    grace_seconds: float = 2,
) -> None:
    """親と子を terminate し、残れば kill へ昇格する。"""
    # 既に終了していれば何もしない。
    if process.poll() is not None:
        return
    if os.name == "nt":
        # /T で子プロセスまで止め、パイプ占有を外す。
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True,
            text=True,
            check=False,
        )
        try:
            process.wait(timeout=max(0.1, grace_seconds))
        except subprocess.TimeoutExpired:
            process.kill()
        return
    try:
        # 先にグループへ SIGTERM を送る。
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        process.terminate()
    deadline = time.time() + max(0.0, grace_seconds)
    # 猶予内に終われば kill しない。
    while time.time() < deadline:
        if process.poll() is not None:
            return
        time.sleep(0.05)
    try:
        # SIGTERM を無視する Worker は SIGKILL する。
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        process.kill()


def wait_process(
    process: subprocess.Popen[str],
    timeout_seconds: float,
    cancelled: Callable[[], bool] | None = None,
    stdin_text: str | None = None,
    grace_seconds: float = 2,
) -> tuple[str, str]:
    """タイムアウトとキャンセルを見ながら出力を回収する。"""
    if stdin_text is not None and process.stdin is not None:
        # Worker へ入力を渡したら stdin を閉じる。
        process.stdin.write(stdin_text)
        process.stdin.close()
        process.stdin = None
    deadline = time.time() + max(0.1, float(timeout_seconds))
    while True:
        remaining = deadline - time.time()
        # 制限時間を超えたらグループごと止める。
        if remaining <= 0:
            kill_process_tree(process, grace_seconds)
            drain_process(process)
            raise TimeoutError("Worker が制限時間内に終わりませんでした。")
        try:
            # 短い待ちでキャンセルフラグを確認できるようにする。
            stdout, stderr = process.communicate(timeout=min(0.4, remaining))
            return stdout or "", stderr or ""
        except subprocess.TimeoutExpired:
            # キャンセル要求があれば terminate から kill へ進める。
            if cancelled is not None and cancelled():
                kill_process_tree(process, grace_seconds)
                drain_process(process)
                raise InterruptedError("Worker はキャンセルされました。")
