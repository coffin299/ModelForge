"""外部 Worker の起動、待機、プロセスグループ終了。"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from typing import Any, Callable


def process_group_kwargs() -> dict[str, Any]:
    """子プロセスを独立グループで起動するための Popen 引数。"""
    # Windows は新しいプロセスグループにする。
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    # POSIX はセッションを分け、killpg できるようにする。
    return {"start_new_session": True}


def attach_process_group(process: subprocess.Popen[str]) -> subprocess.Popen[str]:
    """起動直後のプロセスグループ ID と通信ロックを保存する。"""
    # 親が先に死んでも、保存した ID でグループを辿れるようにする。
    process._mf_group_id = _capture_group_id(process)  # type: ignore[attr-defined]
    # communicate の同時呼び出しでパイプが壊れないようにする。
    process._mf_io_lock = threading.Lock()  # type: ignore[attr-defined]
    # キャンセル側は旗だけ立て、待機側が回収する。
    process._mf_cancelled = False  # type: ignore[attr-defined]
    return process


def drain_process(
    process: subprocess.Popen[str],
    timeout_seconds: float = 2,
) -> tuple[str, str]:
    """パイプを読み切って communicate が残らないようにする。"""
    try:
        # 終了後でもパイプが残ると呼び出し側が止まる。
        stdout, stderr = _communicate(process, timeout_seconds)
        return stdout or "", stderr or ""
    except subprocess.TimeoutExpired:
        # まだ握っている場合は強制終了して再読込する。
        kill_process_tree(process, grace_seconds=0)
        try:
            stdout, stderr = _communicate(process, timeout_seconds)
            return stdout or "", stderr or ""
        except subprocess.TimeoutExpired:
            return "", ""


def kill_process_tree(
    process: subprocess.Popen[str],
    grace_seconds: float = 2,
) -> bool:
    """親と子を terminate し、残れば kill へ昇格する。グループが止まったら True。"""
    group_id = int(getattr(process, "_mf_group_id", None) or _capture_group_id(process))
    parent_alive = process.poll() is None
    if os.name == "nt":
        # 親が死んでいても、保存 PID と子孫を止める。
        _windows_kill_tree(group_id)
        if parent_alive:
            try:
                process.wait(timeout=max(0.1, grace_seconds))
            except subprocess.TimeoutExpired:
                process.kill()
        return process_group_stopped(process)
    try:
        # 保存済みグループへ SIGTERM を送る。親死亡後も同じ ID を使う。
        os.killpg(group_id, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        if parent_alive:
            process.terminate()
    deadline = time.time() + max(0.0, grace_seconds)
    # 親が先に終わっても、子が残っていれば猶予後に SIGKILL する。
    while time.time() < deadline:
        if process_group_stopped(process):
            return True
        time.sleep(0.05)
    try:
        # SIGTERM を無視する Worker は SIGKILL する。
        os.killpg(group_id, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        if process.poll() is None:
            process.kill()
    # 強制終了後もグループが消えるまで短く待つ。
    kill_deadline = time.time() + 1.0
    while time.time() < kill_deadline:
        if process_group_stopped(process):
            return True
        time.sleep(0.05)
    return process_group_stopped(process)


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
        # キャンセル旗が立っていれば、待機側から止める。
        if _is_cancelled(process, cancelled):
            kill_process_tree(process, grace_seconds)
            drain_process(process)
            raise InterruptedError("Worker はキャンセルされました。")
        try:
            # 短い待ちでキャンセルフラグを確認できるようにする。
            stdout, stderr = _communicate(process, min(0.4, remaining))
            # kill 後に communicate が返っても、キャンセルは成功扱いにしない。
            if _is_cancelled(process, cancelled):
                raise InterruptedError("Worker はキャンセルされました。")
            return stdout or "", stderr or ""
        except subprocess.TimeoutExpired:
            continue


def process_stopped(process: subprocess.Popen[str] | None) -> bool:
    """親プロセスが実際に終了しているかを返す。"""
    # 未起動は停止済みとは扱わない。
    if process is None:
        return False
    return process.poll() is not None


def process_group_stopped(process: subprocess.Popen[str] | None) -> bool:
    """親と保存済みグループの子が実際に終了しているかを返す。"""
    if process is None:
        return False
    # 親が生きていればグループも残っている。
    if process.poll() is None:
        return False
    group_id = int(getattr(process, "_mf_group_id", None) or process.pid)
    if os.name == "nt":
        # 親死亡後も子孫 PID が残っていれば未停止。
        return not _windows_descendants(group_id)
    try:
        # シグナル 0 でグループの生存だけ確認する。
        os.killpg(group_id, 0)
        return False
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    except OSError:
        return True


def request_cancel(process: subprocess.Popen[str] | None) -> bool:
    """キャンセル旗を立ててグループを止め、実際に止まったら True。"""
    if process is None:
        return False
    process._mf_cancelled = True  # type: ignore[attr-defined]
    kill_process_tree(process)
    # 待機側が drain する前提で、グループ全体の終了を確認する。
    deadline = time.time() + 3
    while time.time() < deadline:
        if process_group_stopped(process):
            return True
        time.sleep(0.05)
    return process_group_stopped(process)


def _capture_group_id(process: subprocess.Popen[str]) -> int:
    """起動直後のグループ ID を取る。失敗時は PID を使う。"""
    if os.name == "nt":
        return int(process.pid)
    try:
        return int(os.getpgid(process.pid))
    except (ProcessLookupError, PermissionError, OSError):
        return int(process.pid)


def _communicate(
    process: subprocess.Popen[str],
    timeout_seconds: float,
) -> tuple[str, str]:
    """同じプロセスへの communicate を直列化する。"""
    lock = getattr(process, "_mf_io_lock", None)
    if lock is None:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
        return stdout or "", stderr or ""
    # キャンセル側と待機側が同時にパイプを読まないようにする。
    with lock:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
        return stdout or "", stderr or ""


def _is_cancelled(
    process: subprocess.Popen[str],
    cancelled: Callable[[], bool] | None,
) -> bool:
    """プロセス旗か呼び出し側コールバックでキャンセルを判定する。"""
    if getattr(process, "_mf_cancelled", False):
        return True
    return bool(cancelled is not None and cancelled())


def _windows_kill_tree(root_pid: int) -> None:
    """Windows で保存 PID とその子孫を強制終了する。"""
    # 親が生きていれば /T で木ごと止める。
    subprocess.run(
        ["taskkill", "/PID", str(root_pid), "/T", "/F"],
        capture_output=True,
        text=True,
        check=False,
    )
    # 親死亡後は /T が届かないことがあるので、残子孫を個別に止める。
    for child_pid in _windows_descendants(root_pid):
        subprocess.run(
            ["taskkill", "/PID", str(child_pid), "/T", "/F"],
            capture_output=True,
            text=True,
            check=False,
        )


def _windows_descendants(root_pid: int) -> list[int]:
    """保存 PID を親に持つ子孫プロセスを列挙する。"""
    children_map = _windows_children_map()
    found: list[int] = []
    stack = list(children_map.get(int(root_pid), []))
    seen: set[int] = set()
    # 親が死んでいても、PPID が残っている子孫を辿る。
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        found.append(pid)
        stack.extend(children_map.get(pid, []))
    return found


def _windows_children_map() -> dict[int, list[int]]:
    """Windows の親子関係をスナップショットする。"""
    mapping: dict[int, list[int]] = {}
    try:
        import ctypes
        from ctypes import wintypes
    except ImportError:
        return mapping

    class ProcessEntry32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    snapshot = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)
    if snapshot == wintypes.HANDLE(-1).value:
        return mapping
    entry = ProcessEntry32W()
    entry.dwSize = ctypes.sizeof(ProcessEntry32W)
    try:
        # 先頭から全プロセスを歩き、親 PID ごとに子を集める。
        more = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            parent = int(entry.th32ParentProcessID)
            pid = int(entry.th32ProcessID)
            mapping.setdefault(parent, []).append(pid)
            more = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(snapshot)
    return mapping
