"""第9回再テスト（#7 帰属の横取り、#17 残件）の回帰テスト。"""

from __future__ import annotations

import asyncio
import hashlib
import io
import os
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator
from unittest.mock import patch

from modelforge import procutil

_ROOT = Path(__file__).resolve().parents[1]
# 偽の /proc で使う、テストプロセス自身の PID。
_SELF_PID = 4242
# 偽の /proc に置く付け替え孤児の PID。
_ORPHAN_PID = 999


def _worker(
    pid: int,
    attach: str,
    sequence: int,
    closed: str | None = None,
    returncode: int | None = 0,
) -> SimpleNamespace:
    """追跡中の Worker を模した入れ物を作る。"""
    return SimpleNamespace(
        pid=pid,
        returncode=returncode,
        poll=lambda: returncode,
        _mf_group_id=pid,
        _mf_seen_pids={pid},
        _mf_seen_starts={pid: attach},
        _mf_heuristic_pids=set(),
        _mf_attach_start=attach,
        _mf_attach_seq=sequence,
        _mf_closed_tick=closed,
    )


@contextmanager
def _fake_proc(born: str, tracked: list[SimpleNamespace]) -> Iterator[None]:
    """孤児が 1 つ付け替わった /proc を差し替える。"""
    fake_os = SimpleNamespace(name="posix", getpid=lambda: _SELF_PID)
    with patch.object(procutil, "os", fake_os), \
            patch.object(procutil, "_TRACKED_PROCESSES", tracked), \
            patch.object(procutil, "_proc_pid_parents",
                         return_value=[(_ORPHAN_PID, _SELF_PID)]), \
            patch.object(procutil, "_posix_starttime",
                         lambda pid: born if pid == _ORPHAN_PID else None), \
            patch.object(procutil, "_posix_group_members", return_value=[]), \
            patch.object(procutil, "_posix_session_members", return_value=[]), \
            patch.object(procutil, "_cgroup_member_pids", return_value=[]), \
            patch.object(procutil, "_protected_popen_pids", return_value=set()), \
            patch.object(procutil, "_pid_alive",
                         lambda pid: pid == _ORPHAN_PID):
        yield


class NinthAttributionTests(unittest.TestCase):
    """#7 前 Worker による次 Worker の孤児の横取り。"""

    def test_stopped_worker_does_not_steal_next_workers_orphan(self) -> None:
        # A の停止確認と同じ tick で B が起き、B の孫が生まれた状況。
        previous = _worker(100, "50", 1, closed="101")
        current = _worker(200, "100", 2, returncode=None)
        with _fake_proc("100", [previous, current]):
            procutil._remember_descendants(previous)
            self.assertEqual(procutil._adopted_worker_pids(previous), [])
            self.assertEqual(
                procutil._adopted_worker_pids(current), [_ORPHAN_PID]
            )

    def test_claim_before_registration_does_not_hide_orphan(self) -> None:
        # B の登録前に A が孤児を見ても、B の停止判定からは消えない。
        previous = _worker(100, "50", 1, closed="101")
        current = _worker(200, "100", 2, returncode=None)
        tracked = [previous]
        with _fake_proc("100", tracked):
            procutil._remember_descendants(previous)
            tracked.append(current)
            self.assertEqual(
                procutil._adopted_worker_pids(current), [_ORPHAN_PID]
            )
            # 新しい Worker が登録されたら、A は推定分を手放す。
            self.assertEqual(procutil._alive_remembered_pids(previous), [])

    def test_open_older_worker_guess_does_not_exclude_newer(self) -> None:
        # 両方とも未停止なら、どちらも停止扱いにしない（安全側）。
        older = _worker(100, "50", 1, returncode=None)
        newer = _worker(200, "100", 2, returncode=None)
        with _fake_proc("100", [older, newer]):
            procutil._remember_descendants(older)
            self.assertEqual(
                procutil._adopted_worker_pids(newer), [_ORPHAN_PID]
            )
            self.assertEqual(
                procutil._adopted_worker_pids(older), [_ORPHAN_PID]
            )

    def test_closed_workers_records_are_not_ownership_evidence(self) -> None:
        # 停止確認済み Worker の古い記録は、除外の根拠にしない。
        previous = _worker(100, "50", 1, closed="60")
        previous._mf_seen_pids.add(_ORPHAN_PID)
        current = _worker(200, "70", 2, returncode=None)
        with _fake_proc("90", [previous, current]):
            self.assertEqual(
                procutil._adopted_worker_pids(current), [_ORPHAN_PID]
            )

    def test_direct_record_of_open_worker_still_excludes(self) -> None:
        # 直接の子孫として見た記録は、引き続き他 Worker を除外する。
        owner = _worker(100, "50", 1, returncode=None)
        owner._mf_seen_pids.add(_ORPHAN_PID)
        owner._mf_seen_starts[_ORPHAN_PID] = "90"
        other = _worker(200, "70", 2, returncode=None)
        with _fake_proc("90", [owner, other]):
            self.assertEqual(procutil._adopted_worker_pids(other), [])

    def test_finished_records_are_pruned(self) -> None:
        running = _worker(1, "1", 1, returncode=None)
        finished = [_worker(n, str(n), n, closed=str(n)) for n in range(2, 40)]
        tracked = [running, *finished]
        with patch.object(procutil, "_TRACKED_PROCESSES", tracked):
            procutil._prune_tracked_processes()
            kept = list(procutil._TRACKED_PROCESSES)
        self.assertIn(running, kept)
        self.assertLessEqual(len(kept), 1 + procutil._CLOSED_HISTORY)
        # 直近に起動した停止済み記録は残す。
        self.assertIn(finished[-1], kept)

    def test_watcher_exits_as_soon_as_stop_is_confirmed(self) -> None:
        worker = SimpleNamespace(pid=100, _mf_closed_tick=None)
        calls: list[int] = []

        def _stopped(process: SimpleNamespace) -> bool:
            calls.append(1)
            process._mf_closed_tick = "10"
            return True

        class _InlineThread:
            def __init__(self, target, daemon=True) -> None:
                self.target = target

            def start(self) -> None:
                self.target()

        fake_threading = SimpleNamespace(Thread=_InlineThread)
        with patch.object(procutil, "threading", fake_threading), \
                patch.object(procutil, "process_group_stopped", _stopped):
            procutil._start_descendant_watcher(worker)
        self.assertEqual(len(calls), 1)


class _Response:
    """requests の応答の代わり。"""

    def __init__(
        self,
        payload: Any = None,
        status: int = 200,
        body: bytes = b"",
        on_chunk: Any = None,
    ) -> None:
        self.status_code = status
        self.headers = {"Content-Length": str(len(body))} if body else {}
        self._payload = payload
        self._body = body
        self._on_chunk = on_chunk

    def json(self) -> Any:
        return self._payload

    def iter_content(self, chunk_size: int) -> Iterator[bytes]:
        # 取得の途中で、テスト側の操作を差し込む。
        if self._on_chunk is not None:
            self._on_chunk()
        yield self._body

    def close(self) -> None:
        pass

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *_args: object) -> None:
        pass


class NinthExternalModelTests(unittest.TestCase):
    """#17 外部サーバのモデル ID 照合。"""

    def _load(self, payload: Any) -> tuple[Any, Exception | None]:
        from modelforge.engines import llama_runtime
        from modelforge.errors import ProviderError
        from modelforge.prompt.providers import llamacpp

        runtime = llama_runtime.LlamaRuntime()
        provider = llamacpp.LlamaCppPromptProvider("http://127.0.0.1:9", "demo")
        response = _Response(payload)
        with patch.object(llamacpp, "get_llama_runtime", lambda: runtime), \
                patch.object(runtime, "discover_executable", return_value=None), \
                patch.object(llamacpp.requests, "get", return_value=response):
            try:
                asyncio.run(provider.load_model({}))
            except ProviderError as exc:
                return provider, exc
        return provider, None

    def test_missing_or_different_model_is_not_reported_loaded(self) -> None:
        for payload in (
            {"data": []},
            {"data": [{"id": "other-model"}]},
            {"data": "demo"},
            {"data": ["demo"]},
            {"models": [{"name": 123}]},
        ):
            with self.subTest(payload=payload):
                provider, error = self._load(payload)
                self.assertIsNotNone(error)
                self.assertFalse(provider.loaded)

    def test_matching_model_path_and_extension_is_loaded(self) -> None:
        provider, error = self._load({"data": [{"id": "/srv/Demo.gguf"}]})
        self.assertIsNone(error)
        self.assertTrue(provider.loaded)
        self.assertEqual(provider._served_id, "/srv/Demo.gguf")


class _EngineTestCase(unittest.TestCase):
    """runtime を一時ディレクトリへ向けた設定を用意する。"""

    def setUp(self) -> None:
        from modelforge.config import load_config

        self.temp = tempfile.TemporaryDirectory()
        config = load_config(_ROOT)
        self.config = replace(
            config,
            storage=replace(config.storage, runtime=Path(self.temp.name)),
            download=replace(config.download, retries=1),
        )
        self.engines = Path(self.temp.name) / "engines"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _commands(self) -> list[list[str]]:
        """pip を実行せず、組み立てたコマンドだけ集める。"""
        from modelforge.engines import setup

        commands: list[list[str]] = []
        python = Path(self.temp.name) / "venv" / "python.exe"
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_bytes(b"x")
        with patch.object(setup, "diffusers_python", return_value=python), \
                patch.object(setup, "_assert_isolated_python"), \
                patch.object(setup, "_diffusers_importable", return_value=True), \
                patch.object(setup, "_run_pip", commands.append), \
                patch.dict(os.environ, {"MODELFORGE_DIFFUSERS_PYTHON": ""}):
            setup._install_diffusers(self.config)
        return commands


class NinthSupplyChainTests(_EngineTestCase):
    """#17 pip の推移的依存固定と取得元の固定。"""

    def test_pip_installs_only_locked_packages(self) -> None:
        commands = self._commands()
        for command in commands:
            self.assertIn("--isolated", command)
            self.assertIn("--no-deps", command)
            self.assertIn("--only-binary=:all:", command)
            self.assertIn("--index-url", command)
            self.assertIn("--require-hashes", command)
        # torch と依存の 2 回とも、固定ファイル以外からは指定しない。
        per_command = [
            [arg.split("=", 1)[1] for arg in command if arg.startswith("--requirement=")]
            for command in commands
        ]
        self.assertEqual([len(items) for items in per_command], [1, 1])
        lines: list[str] = []
        for (path,) in per_command:
            text = Path(path).read_text(encoding="utf-8")
            # 日本語コメントを cp932 の pip でも読めるよう、符号化を宣言する。
            self.assertTrue(text.startswith("# -*- coding: utf-8 -*-"))
            lines.extend(
                line for line in text.splitlines()
                if line.strip() and not line.startswith("#")
            )
        self.assertTrue(all("==" in line for line in lines), lines)
        self.assertTrue(all("--hash=sha256:" in line for line in lines))
        # 直接依存の先にある依存まで固定されている。
        for name in (
            "torch==", "huggingface-hub==", "numpy==", "tokenizers==", "urllib3==",
        ):
            self.assertTrue(any(line.startswith(name) for line in lines), name)

    def test_inherited_pip_settings_cannot_change_the_index(self) -> None:
        from modelforge.engines import setup

        captured: list[dict[str, str]] = []

        def fake_step(command: list[str], env: dict[str, str]) -> tuple:
            captured.append(env)
            return 0, "", ""

        def fake_run(command: list[str], **kwargs: Any) -> Any:
            captured.append(kwargs["env"])
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        hostile = {
            "PIP_INDEX_URL": "http://evil.invalid/simple",
            "PIP_EXTRA_INDEX_URL": "http://evil.invalid/simple",
            "PIP_FIND_LINKS": "http://evil.invalid/",
            "PYTHONPATH": "evil",
        }
        with patch.dict(os.environ, hostile), \
                patch.object(setup, "run_step", fake_step, create=True), \
                patch.object(setup.subprocess, "run", fake_run):
            setup._run_pip(["python", "-m", "pip", "install", "demo==1"])
        self.assertEqual(len(captured), 1)
        for key in hostile:
            self.assertNotIn(key, captured[0])
        self.assertEqual(captured[0]["PIP_CONFIG_FILE"], os.devnull)


class NinthInstallControlTests(_EngineTestCase):
    """#17 install のキャンセル、ロールバック、全体タイムアウト。"""

    def test_failed_venv_install_restores_previous_environment(self) -> None:
        from modelforge.engines import setup
        from modelforge.errors import ConfigError

        venv = self.engines / "diffusers-venv"
        venv.mkdir(parents=True)
        (venv / "keep.txt").write_text("old", encoding="utf-8")
        python = venv / "python.exe"

        def failing_pip(_command: list[str]) -> None:
            venv.mkdir(exist_ok=True)
            (venv / "partial.txt").write_text("half", encoding="utf-8")
            raise ConfigError("pip failed")

        with patch.object(setup, "diffusers_python", return_value=python), \
                patch.object(setup, "_assert_isolated_python"), \
                patch.object(setup, "_diffusers_importable", return_value=False), \
                patch.object(setup, "_run_pip", failing_pip), \
                patch.dict(os.environ, {"MODELFORGE_DIFFUSERS_PYTHON": ""}):
            with self.assertRaises(ConfigError):
                setup._install_diffusers(self.config)
        self.assertEqual((venv / "keep.txt").read_text(encoding="utf-8"), "old")
        self.assertFalse((venv / "partial.txt").exists())
        self.assertFalse((self.engines / "diffusers-venv.backup").exists())

    def test_cancel_during_download_keeps_previous_llama(self) -> None:
        from modelforge.download import http
        from modelforge.engines import setup
        from modelforge.engines.install_control import (
            InstallAborted,
            request_install_cancel,
        )

        old = self.engines / "llama.cpp" / "llama-server.exe"
        old.parent.mkdir(parents=True)
        old.write_bytes(b"old")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as handle:
            handle.writestr("llama-server.exe", b"new")
        body = buffer.getvalue()
        asset = {
            "name": "llama-b100-bin-win-cpu-x64.zip",
            "url": "https://github.com/ggml-org/llama.cpp/releases/download/"
                   "b100/llama-b100-bin-win-cpu-x64.zip",
            "size": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
        }
        accepted: list[bool] = []
        response = _Response(
            body=body,
            on_chunk=lambda: accepted.append(request_install_cancel()),
        )
        with patch.object(setup, "_resolve_llama_assets",
                          return_value=("b100", [asset])), \
                patch.object(http.requests, "get", return_value=response):
            with self.assertRaises(InstallAborted):
                setup.install_engines(self.config, consent=True, diffusers=False)
        self.assertEqual(accepted, [True])
        self.assertEqual(old.read_bytes(), b"old")
        self.assertFalse((self.engines / "llama.cpp.staging").exists())
        self.assertFalse(request_install_cancel())

    def _run_sleeper(self, timeout: float, cancel_after: float | None) -> float:
        from modelforge.engines import install_control

        command = [sys.executable, "-B", "-c", "import time; time.sleep(30)"]
        started = time.monotonic()
        with install_control.install_session(timeout):
            if cancel_after is not None:
                threading.Timer(
                    cancel_after, install_control.request_install_cancel
                ).start()
            with self.assertRaises(install_control.InstallAborted) as caught:
                install_control.run_step(command, install_control.isolated_env())
        self.assertNotIsInstance(
            caught.exception, install_control.InstallStopUnconfirmed
        )
        return time.monotonic() - started

    def test_cancel_stops_running_subprocess(self) -> None:
        self.assertLess(self._run_sleeper(60, cancel_after=0.5), 20)

    def test_overall_timeout_stops_running_subprocess(self) -> None:
        self.assertLess(self._run_sleeper(1, cancel_after=None), 20)

    def test_cancel_api_requires_operator_and_reports_idle(self) -> None:
        from fastapi.testclient import TestClient

        from modelforge.api.app import create_app

        client = TestClient(create_app())
        with patch.dict(os.environ, {"MODELFORGE_API_TOKEN": ""}):
            self.assertEqual(
                client.post("/api/engines/install/cancel").status_code, 401
            )
            html = client.get("/").text
            csrf = html.split('modelforge-env-csrf" content="', 1)[1].split('"')[0]
            response = client.post(
                "/api/engines/install/cancel",
                headers={"X-ModelForge-Env-Csrf": csrf},
            )
        self.assertEqual(response.json(), {"cancel_requested": False})


class NinthStatusCacheTests(_EngineTestCase):
    """#17 状態確認の Python 実行をまとめる。"""

    def test_concurrent_status_runs_python_once_until_refresh(self) -> None:
        from modelforge.engines import setup

        calls: list[int] = []

        def slow_check(_python: Path) -> bool:
            calls.append(1)
            time.sleep(0.2)
            return True

        python = Path(self.temp.name) / "python.exe"
        with patch.object(setup, "diffusers_python", return_value=python), \
                patch.object(setup, "_diffusers_importable", slow_check):
            threads = [
                threading.Thread(target=setup.engine_status, args=(self.config,))
                for _ in range(4)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(10)
            status = setup.engine_status(self.config)
            self.assertEqual(len(calls), 1)
            self.assertTrue(status["diffusers_ready"])
            setup.engine_status(self.config, refresh=True)
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
