"""外部 Worker の起動、待機、プロセスグループ終了。"""

from __future__ import annotations

import gc
import itertools
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

# 自プロセスが Popen で起こした子。waitpid で横取りしない。
_OWNED_POPEN: dict[int, subprocess.Popen[Any]] = {}
# 追跡対象プロセス。reaper と子孫走査で共有する。
_TRACKED_PROCESSES: list[subprocess.Popen[Any]] = []
# 付け替え孤児として記録した PID と開始時刻。
_ADOPTED_STARTS: dict[int, str] = {}
_STATE_LOCK = threading.Lock()
# subreaper の有効化と解除を直列化する（_STATE_LOCK より先に取る）。
_SUBREAPER_LOCK = threading.Lock()
# 直近の起動からこの秒数は subreaper を外さない。
_SUBREAPER_QUIET_SECONDS = 2.0
_LAST_SPAWN_AT = 0.0
_SUBREAPER_ON = False
_REAPER_STARTED = False
# 有効化前から居た直下の子。初回だけ記録する。
_INITIAL_CHILDREN: set[int] = set()
_INITIAL_CAPTURED = False
# 同じ tick に起動した Worker も区別できる起動順の連番。
_ATTACH_SEQUENCE = itertools.count(1)
# 停止確認済みの追跡記録を残す件数。
_CLOSED_HISTORY = 8


def process_group_kwargs() -> dict[str, Any]:
    """子プロセスを独立グループで起動するための Popen 引数。"""
    # Windows は新しいプロセスグループにする。
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    # Popen より前に subreaper を有効化し、起動直後の二重 fork も引き取る。
    _enable_child_subreaper()
    # POSIX はセッションを分け、killpg できるようにする。
    return {"start_new_session": True}


def register_owned_process(process: subprocess.Popen[Any]) -> subprocess.Popen[Any]:
    """Popen 直下の子を登録し、reaper が横取りしないようにする。"""
    # PID が取れた子だけを所有対象にする。
    if process.pid:
        with _STATE_LOCK:
            _OWNED_POPEN[int(process.pid)] = process
    return process


def attach_process_group(process: subprocess.Popen[str]) -> subprocess.Popen[str]:
    """起動直後のプロセスグループ ID と通信ロックを保存する。"""
    # 親が先に死んでも、保存した ID でグループを辿れるようにする。
    process._mf_group_id = _capture_group_id(process)  # type: ignore[attr-defined]
    # communicate の同時呼び出しでパイプが壊れないようにする。
    process._mf_io_lock = threading.Lock()  # type: ignore[attr-defined]
    # キャンセル側は旗だけ立て、待機側が回収する。
    process._mf_cancelled = False  # type: ignore[attr-defined]
    # グループを抜けた子孫も後から止められるよう、見た PID を残す。
    process._mf_seen_pids = set()  # type: ignore[attr-defined]
    # PID 再利用で別プロセスを殺さないよう、開始時刻も残す。
    process._mf_seen_starts = {}  # type: ignore[attr-defined]
    # 開始時刻だけで推定した PID。他 Worker を除外する根拠にはしない。
    process._mf_heuristic_pids = set()  # type: ignore[attr-defined]
    # Worker 本体の開始時刻を、付け替え子孫の下限にする（回収前なので必ず読める）。
    process._mf_attach_start = _posix_starttime(int(process.pid)) or "0"  # type: ignore[attr-defined]
    # 同じ tick の Worker を起動順で区別する。
    process._mf_attach_seq = next(_ATTACH_SEQUENCE)  # type: ignore[attr-defined]
    # 木全体の停止を確認した時刻。None の間は追跡窓を開けたままにする。
    process._mf_closed_tick = None  # type: ignore[attr-defined]
    register_owned_process(process)
    # 終わった Worker の記録が溜まり続けないように捨てる。
    _prune_tracked_processes()
    with _STATE_LOCK:
        _TRACKED_PROCESSES.append(process)
    # Linux では親死亡後の孤児を自分へ付け替え、後から辿れるようにする。
    _enable_child_subreaper()
    # 可能なら cgroup へ入れ、二重 fork 後も同じ集合で追う。
    _attach_worker_cgroup(process)
    _remember_descendants(process)
    # 親死亡や setsid の前に子孫 PID を拾い続ける。
    _start_descendant_watcher(process)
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
    # kill 前に子孫 PID を記録し、setsid で抜けた子も追う。
    _remember_descendants(process)
    if os.name == "nt":
        # 親が死んでいても、保存 PID と子孫を止める。
        _windows_kill_tree(group_id)
        if parent_alive:
            try:
                process.wait(timeout=max(0.1, grace_seconds))
            except subprocess.TimeoutExpired:
                process.kill()
        _kill_remembered_pids(process)
        return process_group_stopped(process)
    try:
        # 保存済みグループへ SIGTERM を送る。親死亡後も同じ ID を使う。
        os.killpg(group_id, signal.SIGTERM)
        _kill_remembered_pids(process, sig=signal.SIGTERM)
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
    _kill_remembered_pids(process, sig=signal.SIGKILL)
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
    # 走査中に付け替わった孫を取りこぼさないよう、停止は 2 回連続で確認する。
    for _ in range(2):
        # 1 回でも生存が見えれば、追跡窓を開き直して未停止にする。
        if not _scan_group_stopped(process):
            _reopen_trace_window(process)
            return False
    # 木全体が停止した時刻を記録し、後から生まれた孤児と区別する。
    _close_trace_window(process)
    return True


def _scan_group_stopped(process: subprocess.Popen[str]) -> bool:
    """現在の /proc から 1 回だけ停止状態を調べる。"""
    # 引き取ったゾンビを先に回収し、生存判定を実態へ合わせる。
    _reap_adopted_zombies(process)
    # 親が生きている間にも子孫 PID を記録し、後から抜けた子を追えるようにする。
    _remember_descendants(process)
    # 親が生きていればグループも残っている。
    if process.poll() is None:
        return False
    group_id = int(getattr(process, "_mf_group_id", None) or process.pid)
    # 記録済み子孫が生きていれば、グループを抜けていても未停止。
    if _alive_remembered_pids(process):
        return False
    if os.name == "nt":
        # 親死亡後も子孫 PID が残っていれば未停止。
        return not _windows_descendants(group_id)
    # cgroup に生存プロセスが残っていれば未停止。
    if _cgroup_alive_pids(process):
        return False
    # 付け替え済みの子孫が残っていれば未停止。
    if _adopted_worker_pids(process):
        return False
    try:
        # シグナル 0 でグループの生存だけ確認する。
        os.killpg(group_id, 0)
        # グループにゾンビだけが残る場合は回収して再判定する。
        members = _posix_group_members(group_id)
        if members and all(not _pid_alive(pid) for pid in members):
            _reap_adopted_zombies(process)
            try:
                os.killpg(group_id, 0)
                return False
            except ProcessLookupError:
                return True
            except OSError:
                return True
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


def _start_descendant_watcher(process: subprocess.Popen[str]) -> None:
    """親が先に死んでも、見えた子孫 PID を残す監視を始める。"""
    if getattr(process, "_mf_watch", False):
        return
    process._mf_watch = True  # type: ignore[attr-defined]

    def _watch() -> None:
        # 親と記録済み子孫が残る間は PID を更新する。
        idle_rounds = 0
        # 停止は内部で 2 回確認済みなので、数回続けば監視を終える。
        while idle_rounds < 5:
            # 停止判定は PID の記録とゾンビ回収も兼ねる。
            if process_group_stopped(process):
                # 停止確認済みなら、次の Worker の孤児を拾わないようすぐ終える。
                if getattr(process, "_mf_closed_tick", None) is not None:
                    break
                idle_rounds += 1
            else:
                idle_rounds = 0
            time.sleep(0.01)
        # 監視終了後も、この Worker の追跡集合からは外さない。停止判定が後から来る。

    watcher = threading.Thread(target=_watch, daemon=True)
    watcher.start()


def _remember_descendants(process: subprocess.Popen[str]) -> None:
    """今見えている子孫 PID をプロセスへ残す。"""
    seen = getattr(process, "_mf_seen_pids", None)
    if seen is None:
        seen = set()
        process._mf_seen_pids = seen  # type: ignore[attr-defined]
    starts = getattr(process, "_mf_seen_starts", None)
    if starts is None:
        starts = {}
        process._mf_seen_starts = starts  # type: ignore[attr-defined]
    heuristic = getattr(process, "_mf_heuristic_pids", None)
    if heuristic is None:
        heuristic = set()
        process._mf_heuristic_pids = heuristic  # type: ignore[attr-defined]
    root = int(getattr(process, "_mf_group_id", None) or process.pid)
    _remember_pid(seen, starts, root)
    if os.name == "nt":
        for pid in _windows_descendants(root):
            _remember_pid(seen, starts, int(pid))
        return
    # 親子・グループ・セッション・cgroup で確かめられた PID は直接の証拠にする。
    direct = set(_posix_descendants(root))
    # setsid 前なら、同じプロセスグループの PID も残す。
    direct.update(_posix_group_members(root))
    # 同じセッションの PID も、setsid 前に残す。
    direct.update(_posix_session_members(root))
    # cgroup に残る子孫は、二重 fork 後でも同じ集合にいる。
    direct.update(_cgroup_member_pids(process))
    # 直接の子孫の子も、親死亡前に拾う。
    direct.update(_posix_children_of(seen - heuristic))
    for pid in direct:
        _remember_pid(seen, starts, int(pid))
        # 後から直接確認できた PID は推定から外す。
        heuristic.discard(int(pid))
    # subreaper 配下へ付け替わった子孫は、開始時刻による推定を含む。
    guessed = set(_adopted_worker_pids(process, include_dead=True))
    # 推定した PID の子も推定のまま追う。
    if heuristic:
        guessed.update(_posix_children_of(set(heuristic)))
    for pid in guessed - direct:
        # 直接記録済みの PID は推定へ格下げしない。
        if pid not in seen:
            heuristic.add(int(pid))
        _remember_pid(seen, starts, int(pid))


def _remember_pid(seen: set[int], starts: dict[int, str], pid: int) -> None:
    """PID と、取れた開始時刻を記録する。"""
    seen.add(int(pid))
    start = _posix_starttime(int(pid))
    # 開始時刻が取れたときだけ照合用に残す。
    if start:
        starts[int(pid)] = start


def _posix_descendants(root_pid: int) -> list[int]:
    """POSIX で保存 PID を親に持つ子孫を列挙する。"""
    mapping: dict[int, list[int]] = {}
    proc = _proc_pid_parents()
    for pid, parent in proc:
        mapping.setdefault(parent, []).append(pid)
    found: list[int] = []
    stack = list(mapping.get(int(root_pid), []))
    seen: set[int] = set()
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        found.append(pid)
        stack.extend(mapping.get(pid, []))
    return found


def _posix_children_of(parents: set[int]) -> list[int]:
    """指定 PID 集合を親に持つ子を返す。"""
    found: list[int] = []
    for pid, parent in _proc_pid_parents():
        if parent in parents:
            found.append(pid)
    return found


def _enable_child_subreaper() -> None:
    """Linux で孤児プロセスの付け替え先を自分にする。"""
    global _SUBREAPER_ON, _REAPER_STARTED, _INITIAL_CHILDREN
    global _INITIAL_CAPTURED, _LAST_SPAWN_AT
    if os.name == "nt" or not hasattr(os, "getpid"):
        return
    # 解除側と交互に走ると、孤児が init へ逃げるので直列化する。
    with _SUBREAPER_LOCK:
        # 起動予定を記録し、直後の解除を抑える。
        _LAST_SPAWN_AT = time.monotonic()
        try:
            import ctypes

            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            # 有効化前の直下プロセスは、後から来た孤児と混ぜない。空でも撮り直さない。
            if not _INITIAL_CAPTURED:
                _INITIAL_CHILDREN = {
                    pid for pid, parent in _proc_pid_parents() if parent == os.getpid()
                }
                _INITIAL_CAPTURED = True
            # PR_SET_CHILD_SUBREAPER = 36。失敗しても追跡不能時は stopped を断言しない。
            libc.prctl(36, 1, 0, 0, 0)
            _SUBREAPER_ON = True
        except (AttributeError, OSError, ValueError):
            return
        # 引き取ったゾンビを放置しない回収役を一度だけ起こす。
        if not _REAPER_STARTED:
            _REAPER_STARTED = True
            thread = threading.Thread(target=_reaper_loop, daemon=True)
            thread.start()


def _reaper_loop() -> None:
    """追跡対象と無関係ゾンビを回収し続ける。"""
    while True:
        try:
            # 停止確認済みの木は走査せず、負荷で追跡が遅れないようにする。
            for process in _open_tracked_processes():
                _reap_adopted_zombies(process)
            _reap_unrelated_zombies()
            _maybe_disable_subreaper()
        except Exception:
            # 回収失敗で監視自体は止めない。
            pass
        time.sleep(0.05)


def _maybe_disable_subreaper() -> None:
    """追跡対象が全て止まったら subreaper を外し、恒久有効化を避ける。"""
    global _SUBREAPER_ON
    if os.name == "nt" or not _SUBREAPER_ON:
        return
    with _SUBREAPER_LOCK:
        # 起動準備中や起動直後は外さない。
        if time.monotonic() - _LAST_SPAWN_AT < _SUBREAPER_QUIET_SECONDS:
            return
        # まだ停止を確認できていない追跡対象があれば外さない。
        for process in _open_tracked_processes():
            if not process_group_stopped(process):
                return
        try:
            import ctypes

            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            libc.prctl(36, 0, 0, 0, 0)
            _SUBREAPER_ON = False
        except (AttributeError, OSError, ValueError):
            return


def _open_tracked_processes() -> list[subprocess.Popen[str]]:
    """停止をまだ確認していない追跡対象を返す。"""
    with _STATE_LOCK:
        tracked = list(_TRACKED_PROCESSES)
    return [
        process
        for process in tracked
        if getattr(process, "_mf_closed_tick", None) is None
    ]


def _close_trace_window(process: subprocess.Popen[str]) -> None:
    """木全体の停止時刻を記録する。以後に生まれた孤児は数えない。"""
    if os.name == "nt" or getattr(process, "_mf_closed_tick", None) is not None:
        return
    ticks = _boot_ticks()
    # 時刻が読めない環境では窓を閉じず、未停止側へ倒す。
    if ticks is None:
        return
    # starttime の丸め分として 1 tick の余裕を持たせる。
    process._mf_closed_tick = ticks + 1  # type: ignore[attr-defined]
    # 直前にゾンビ化した子孫も回収してから閉じる。
    _reap_adopted_zombies(process)


def _reopen_trace_window(process: subprocess.Popen[str]) -> None:
    """生存が見えたら、停止時刻の記録を取り消す。"""
    if getattr(process, "_mf_closed_tick", None) is not None:
        process._mf_closed_tick = None  # type: ignore[attr-defined]
        # 剪定済みでも生存があれば、reaper の対象へ戻す。
        with _STATE_LOCK:
            if all(item is not process for item in _TRACKED_PROCESSES):
                _TRACKED_PROCESSES.append(process)


def _boot_ticks() -> int | None:
    """/proc の starttime と同じ単位で、起動からの経過を返す。"""
    try:
        return int(time.clock_gettime(time.CLOCK_BOOTTIME) * os.sysconf("SC_CLK_TCK"))
    except (AttributeError, OSError, ValueError):
        return None


def _protected_popen_pids() -> set[int]:
    """まだ Popen が回収していない直下の子 PID。"""
    protected: set[int] = set()
    with _STATE_LOCK:
        owned_items = list(_OWNED_POPEN.items())
    for pid, process in owned_items:
        # 未回収の Popen 子は横取りしない。
        if process.returncode is None:
            protected.add(int(pid))
        else:
            with _STATE_LOCK:
                _OWNED_POPEN.pop(int(pid), None)
    # テストなど未登録の Popen も、未回収なら守る。
    for obj in gc.get_objects():
        try:
            if isinstance(obj, subprocess.Popen) and obj.returncode is None and obj.pid:
                protected.add(int(obj.pid))
        except Exception:
            continue
    return protected


def _reap_adopted_zombies(process: subprocess.Popen[str] | None = None) -> None:
    """記録済み子孫のうち、自分が引き取ったゾンビだけを waitpid する。"""
    if os.name == "nt":
        return
    pids: set[int] = set()
    if process is not None:
        pids.update(int(pid) for pid in getattr(process, "_mf_seen_pids", set()) or [])
        pids.update(_adopted_worker_pids(process, include_dead=True))
        pids.update(_cgroup_member_pids(process))
        # Popen 本体は communicate / poll に任せる。
        pids.discard(int(process.pid))
    self_pid = os.getpid()
    zombies = [
        pid
        for pid in pids
        # 自分が親になったゾンビだけが回収対象。
        if pid > 0 and pid != self_pid
        and _posix_state(pid) == "Z"
        and _posix_ppid(pid) == self_pid
    ]
    # 重い Popen 走査は、ゾンビがあるときだけ行う。
    if not zombies:
        return
    protected = _protected_popen_pids()
    for pid in zombies:
        if pid in protected:
            continue
        # 開始時刻が変わった PID は別人なので回収対象にしない。
        if process is not None and not _same_start(process, pid):
            continue
        _waitpid_pid(pid)


def _reap_unrelated_zombies() -> None:
    """Worker と無関係でも、自分が引き取ったゾンビは溜めない。"""
    if os.name == "nt" or not _SUBREAPER_ON:
        return
    protected = _protected_popen_pids()
    self_pid = os.getpid()
    tracked_pids: set[int] = set()
    with _STATE_LOCK:
        adopted = dict(_ADOPTED_STARTS)
    # 停止確認済みの木のゾンビは、ここでまとめて回収する。
    for process in _open_tracked_processes():
        tracked_pids.update(int(pid) for pid in getattr(process, "_mf_seen_pids", set()) or [])
        tracked_pids.add(int(process.pid))
    for pid, parent in _proc_pid_parents():
        if parent != self_pid:
            continue
        if pid in protected or pid in _INITIAL_CHILDREN or pid in tracked_pids:
            continue
        if _posix_state(pid) != "Z":
            # 生きている無関係孤児は殺さず、開始時刻だけ覚える。
            start = _posix_starttime(pid)
            if start:
                with _STATE_LOCK:
                    _ADOPTED_STARTS[pid] = start
            continue
        expected = adopted.get(pid)
        current = _posix_starttime(pid)
        # 開始時刻を知っている場合は、再利用 PID を回収しない。
        if expected and current and expected != current:
            continue
        _waitpid_pid(pid)
        with _STATE_LOCK:
            _ADOPTED_STARTS.pop(pid, None)


def _waitpid_pid(pid: int) -> None:
    """指定 PID だけをノンブロッキングで回収する。"""
    try:
        os.waitpid(int(pid), os.WNOHANG)
    except (ChildProcessError, ProcessLookupError, OSError):
        return


def _adopted_worker_pids(
    process: subprocess.Popen[str],
    include_dead: bool = False,
) -> list[int]:
    """subreaper により自分の子になった、この Worker 由来の PID。"""
    if os.name == "nt":
        return []
    self_pid = os.getpid()
    children = [pid for pid, parent in _proc_pid_parents() if parent == self_pid]
    # 直下の子が無ければ、付け替え孤児も無い。
    if not children:
        return []
    seen = set(getattr(process, "_mf_seen_pids", set()) or [])
    starts = dict(getattr(process, "_mf_seen_starts", {}) or {})
    group_id = int(getattr(process, "_mf_group_id", None) or process.pid)
    same_group = set(_posix_group_members(group_id)) | set(
        _posix_session_members(group_id)
    )
    cgroup_pids = set(_cgroup_member_pids(process))
    protected = _protected_popen_pids()
    found: list[int] = []
    for pid in children:
        if pid in protected or pid == int(process.pid) or pid in _INITIAL_CHILDREN:
            continue
        belongs = False
        start = _posix_starttime(pid)
        # 一度見た子孫は、新しい Worker へ譲った推定分を除き同じ Worker とする。
        if (
            pid in seen
            and _same_start_values(starts.get(pid), start)
            and not _is_ceded(process, pid, start)
        ):
            belongs = True
        # 同じグループ / セッション、または cgroup なら Worker 由来。
        elif pid in same_group or pid in cgroup_pids:
            belongs = True
        # 木が生きていた期間に生まれた付け替え孤児を拾う。
        elif (
            _born_while_worker_alive(process, start)
            and not _owned_by_other_worker(process, pid)
            and not _ceded_to_newer_worker(process, start)
        ):
            belongs = True
        if not belongs:
            continue
        if include_dead or _pid_alive(pid):
            found.append(pid)
    return found


def _born_while_worker_alive(process: subprocess.Popen[str], start: str | None) -> bool:
    """開始時刻が Worker 起動から停止確認までの間なら True。"""
    if not start:
        return False
    attach_start = str(getattr(process, "_mf_attach_start", "0") or "0")
    if not _start_not_before(start, attach_start):
        return False
    closed = getattr(process, "_mf_closed_tick", None)
    # 停止をまだ確認していなければ、監視の速さに関係なく拾う。
    if closed is None:
        return True
    try:
        return int(start) <= int(closed)
    except ValueError:
        return True


def _owned_by_other_worker(process: subprocess.Popen[str], pid: int) -> bool:
    """未停止の別 Worker が、直接の子孫として持つ PID かを返す。"""
    with _STATE_LOCK:
        tracked = list(_TRACKED_PROCESSES)
    for other in tracked:
        if other is process:
            continue
        # 停止確認済み Worker の記録は古いので根拠にしない。
        if getattr(other, "_mf_closed_tick", None) is not None:
            continue
        if pid == int(other.pid):
            return True
        # 時刻だけの推定は除外の根拠にしない（横取りで停止誤申告になる）。
        if pid in (getattr(other, "_mf_heuristic_pids", set()) or set()):
            continue
        if pid in (getattr(other, "_mf_seen_pids", set()) or set()):
            # 開始時刻が変わった PID は別人として扱う。
            if _same_start(other, pid):
                return True
    return False


def _attach_order(process: subprocess.Popen[str]) -> tuple[int, int]:
    """起動の新しさを (開始時刻, 連番) で返す。"""
    try:
        start = int(getattr(process, "_mf_attach_start", "0") or "0")
    except ValueError:
        start = 0
    return start, int(getattr(process, "_mf_attach_seq", 0) or 0)


def _ceded_to_newer_worker(
    process: subprocess.Popen[str],
    start: str | None,
) -> bool:
    """停止確認済みなら、出生前に起動した新しい Worker へ孤児を譲る。"""
    # 未停止の Worker は譲らず、両方が未停止扱いになる安全側に倒す。
    if getattr(process, "_mf_closed_tick", None) is None:
        return False
    order = _attach_order(process)
    with _STATE_LOCK:
        tracked = list(_TRACKED_PROCESSES)
    # より新しく起動し、出生時点で生きていた Worker があれば譲る。
    return any(
        other is not process
        and _attach_order(other) > order
        and _born_while_worker_alive(other, start)
        for other in tracked
    )


def _is_ceded(
    process: subprocess.Popen[str],
    pid: int,
    start: str | None,
) -> bool:
    """推定で記録した PID を、新しい Worker へ譲ったかを返す。"""
    # 直接確認した子孫は譲らない。
    if pid not in (getattr(process, "_mf_heuristic_pids", set()) or set()):
        return False
    return _ceded_to_newer_worker(process, start)


def _prune_tracked_processes() -> None:
    """回収済みで停止確認も済んだ古い追跡記録を捨てる。"""
    with _STATE_LOCK:
        finished = [
            process
            for process in _TRACKED_PROCESSES
            if process.returncode is not None
            # Windows は停止時刻を記録しないので、回収済みだけで判断する。
            and (
                os.name == "nt"
                or getattr(process, "_mf_closed_tick", None) is not None
            )
        ]
        # 直近の記録は、孤児を譲る相手として残す。
        stale = {id(process) for process in finished[:-_CLOSED_HISTORY]}
        if stale:
            _TRACKED_PROCESSES[:] = [
                process
                for process in _TRACKED_PROCESSES
                if id(process) not in stale
            ]


def _same_start(process: subprocess.Popen[str], pid: int) -> bool:
    """記録済み開始時刻と現在の開始時刻が一致するか。"""
    starts = getattr(process, "_mf_seen_starts", {}) or {}
    expected = starts.get(int(pid))
    current = _posix_starttime(int(pid))
    return _same_start_values(expected, current)


def _same_start_values(expected: str | None, current: str | None) -> bool:
    """開始時刻が両方取れたときだけ不一致を別人とみなす。"""
    if not expected or not current:
        return True
    return expected == current


def _start_not_before(start: str, baseline: str) -> bool:
    """開始時刻が基準以上かを返す。数値化できない場合は通す。"""
    try:
        return int(start) >= int(baseline)
    except ValueError:
        return True


def _attach_worker_cgroup(process: subprocess.Popen[str]) -> None:
    """書ける環境なら Worker を専用 cgroup へ入れる。"""
    if os.name == "nt":
        return
    path = _ensure_worker_cgroup(int(process.pid))
    if path is None:
        return
    try:
        (path / "cgroup.procs").write_text(str(int(process.pid)), encoding="utf-8")
        process._mf_cgroup = str(path)  # type: ignore[attr-defined]
    except OSError:
        return


def _ensure_worker_cgroup(pid: int) -> Path | None:
    """現在の cgroup 配下に Worker 用ディレクトリを作る。"""
    current = _current_cgroup_dir()
    if current is None:
        return None
    target = current / f"modelforge-{os.getpid()}-{pid}"
    try:
        target.mkdir(exist_ok=True)
        return target
    except OSError:
        return None


def _current_cgroup_dir() -> Path | None:
    """自分の cgroup v2 ディレクトリを返す。"""
    try:
        text = Path("/proc/self/cgroup").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        # cgroup v2 は 0::/path 形式。
        if line.startswith("0::"):
            rel = line.split(":", 2)[-1].lstrip("/")
            base = Path("/sys/fs/cgroup") / rel
            if base.is_dir():
                return base
    unified = Path("/sys/fs/cgroup")
    return unified if unified.is_dir() else None


def _cgroup_member_pids(process: subprocess.Popen[str]) -> list[int]:
    """Worker cgroup にいる PID を返す。"""
    raw = getattr(process, "_mf_cgroup", None)
    if not raw:
        return []
    path = Path(str(raw)) / "cgroup.procs"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    found: list[int] = []
    for line in lines:
        if line.strip().isdigit():
            found.append(int(line.strip()))
    return found


def _cgroup_alive_pids(process: subprocess.Popen[str]) -> list[int]:
    """Worker cgroup に残る生存 PID を返す。"""
    alive: list[int] = []
    for pid in _cgroup_member_pids(process):
        if pid == int(process.pid) and process.poll() is not None:
            continue
        if _pid_alive(pid) and _same_start(process, pid):
            alive.append(pid)
    return alive


def _posix_group_members(group_id: int) -> list[int]:
    """POSIX で指定プロセスグループに属する PID を返す。"""
    found: list[int] = []
    proc_root = "/proc"
    if not os.path.isdir(proc_root):
        return found
    for name in os.listdir(proc_root):
        if not name.isdigit():
            continue
        fields = _posix_stat_fields(int(name))
        # state, ppid, pgrp の順。pgrp が一致すれば同じグループ。
        if fields and len(fields) >= 3 and int(fields[2]) == int(group_id):
            found.append(int(name))
    return found


def _posix_session_members(session_id: int) -> list[int]:
    """POSIX で指定セッションに属する PID を返す。"""
    found: list[int] = []
    proc_root = "/proc"
    if not os.path.isdir(proc_root):
        return found
    for name in os.listdir(proc_root):
        if not name.isdigit():
            continue
        fields = _posix_stat_fields(int(name))
        # state, ppid, pgrp, session の順。session が一致すれば同じセッション。
        if fields and len(fields) >= 4 and int(fields[3]) == int(session_id):
            found.append(int(name))
    return found


def _proc_pid_parents() -> list[tuple[int, int]]:
    """/proc から PID と PPID を読む。無い環境では空。"""
    rows: list[tuple[int, int]] = []
    proc_root = "/proc"
    if not os.path.isdir(proc_root):
        return rows
    for name in os.listdir(proc_root):
        if not name.isdigit():
            continue
        fields = _posix_stat_fields(int(name))
        if not fields or len(fields) < 2:
            continue
        rows.append((int(name), int(fields[1])))
    return rows


def _posix_stat_fields(pid: int) -> list[str] | None:
    """/proc/pid/stat の comm 以降フィールドを返す。"""
    try:
        with open(f"/proc/{int(pid)}/stat", encoding="utf-8") as handle:
            stat = handle.read()
    except OSError:
        return None
    # comm に空白があっても、最後の ) の後ろが本体。
    close = stat.rfind(")")
    if close < 0:
        return None
    return stat[close + 2 :].split()


def _posix_state(pid: int) -> str | None:
    """プロセス状態文字を返す。"""
    fields = _posix_stat_fields(pid)
    if not fields:
        return None
    return fields[0]


def _posix_ppid(pid: int) -> int | None:
    """親 PID を返す。"""
    fields = _posix_stat_fields(pid)
    if not fields or len(fields) < 2:
        return None
    return int(fields[1])


def _posix_starttime(pid: int) -> str | None:
    """/proc/pid/stat の開始時刻を返す。"""
    fields = _posix_stat_fields(pid)
    # starttime は state から数えて 20 番目（全体の 22 番）。
    if not fields or len(fields) < 20:
        return None
    return fields[19]


def _alive_remembered_pids(process: subprocess.Popen[str]) -> list[int]:
    """記録済み PID のうち、まだ生きているものを返す。"""
    alive: list[int] = []
    starts = getattr(process, "_mf_seen_starts", {}) or {}
    for pid in list(getattr(process, "_mf_seen_pids", set()) or []):
        current_start = _posix_starttime(int(pid)) if os.name != "nt" else None
        recorded = starts.get(int(pid))
        # 開始時刻が変わった PID は、記録した本人ではない。
        if recorded and current_start and recorded != current_start:
            continue
        # 推定分のうち新しい Worker へ譲ったものは数えない。
        if os.name != "nt" and _is_ceded(process, int(pid), current_start):
            continue
        if _pid_alive(int(pid)):
            alive.append(int(pid))
    return alive


def _kill_remembered_pids(
    process: subprocess.Popen[str],
    sig: int | None = None,
) -> None:
    """グループを抜けた記録済み子孫も止める。"""
    _remember_descendants(process)
    for pid in _alive_remembered_pids(process):
        if pid == process.pid and process.poll() is not None:
            continue
        # 開始時刻が一致しない PID は再利用の可能性があるので殺さない。
        if os.name != "nt" and not _same_start(process, pid):
            continue
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                text=True,
                check=False,
            )
            continue
        try:
            os.kill(pid, sig or signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            continue
    _reap_adopted_zombies(process)


def _pid_alive(pid: int) -> bool:
    """指定 PID が生きているかを返す。ゾンビは生存とみなさない。"""
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
            if not handle:
                return False
            exit_code = ctypes.c_ulong()
            ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            ctypes.windll.kernel32.CloseHandle(handle)
            return int(exit_code.value) == 259
        except Exception:
            return False
    # ゾンビは kill(pid, 0) が成功するため、状態を先に見る。
    state = _posix_state(pid)
    if state == "Z":
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    # /proc が無い環境では kill の結果だけを使う。
    if state is None and os.path.isdir("/proc"):
        return False
    return True
