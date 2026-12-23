"""第10回再テスト（Issue #17 の残問題）の回帰テスト。"""

from __future__ import annotations

import asyncio
import hashlib
import io
import os
import sys
import tarfile
import tempfile
import threading
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from modelforge.config import load_config
from modelforge.engines import install_control, setup
from modelforge.errors import ConfigError, DownloadError, ProviderError

_ROOT = Path(__file__).resolve().parents[1]


class _Response:
    """ダウンロードと llama の /models を差し替える応答。"""

    def __init__(self, body: bytes = b"", payload: Any = None) -> None:
        self.status_code = 200
        self.body = body
        self.payload = payload
        self.headers: dict[str, str] = {}

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def iter_content(self, chunk_size: int = 1) -> Any:
        yield self.body

    def json(self) -> Any:
        return self.payload


class _EngineTestCase(unittest.TestCase):
    """runtime を一時ディレクトリへ向け、状態キャッシュを空にする。"""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        config = load_config(_ROOT)
        self.config = replace(
            config,
            storage=replace(config.storage, runtime=Path(self.temp.name)),
            download=replace(config.download, retries=1),
        )
        self.engines = Path(self.temp.name) / "engines"
        setup._IMPORT_CACHE.clear()

    def tearDown(self) -> None:
        setup._IMPORT_CACHE.clear()
        self.temp.cleanup()

    def _zip_asset(self, payload: bytes = b"new") -> tuple[dict[str, Any], bytes]:
        """llama-server を 1 つ含む配布物を作る。"""
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as handle:
            handle.writestr("llama-server.exe", payload)
        body = buffer.getvalue()
        asset = {
            "name": "llama-b100-bin-win-cpu-x64.zip",
            "url": "https://github.com/ggml-org/llama.cpp/releases/download/"
                   "b100/llama-b100-bin-win-cpu-x64.zip",
            "size": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
        }
        return asset, body


class TenthIsolationTests(unittest.TestCase):
    """PYTHONPATH 汚染で、導入済みと誤申告しない。"""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        fake = Path(self.temp.name)
        # 外部パスに、名前だけ同じ偽パッケージを置く。
        for name in ("diffusers", "torch"):
            (fake / f"{name}.py").write_text("", encoding="utf-8")
        self.polluted = {"PYTHONPATH": str(fake)}

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_import_check_ignores_polluted_pythonpath(self) -> None:
        with patch.dict(os.environ, self.polluted):
            ready = setup._diffusers_importable(Path(sys.executable))
        with patch.dict(os.environ, {"PYTHONPATH": ""}):
            baseline = setup._diffusers_importable(Path(sys.executable))
        # 汚染の有無で結果が変わらない（本体環境に torch が無ければ False）。
        self.assertEqual(ready, baseline)

    def test_import_check_does_not_inherit_python_variables(self) -> None:
        captured: dict[str, Any] = {}

        def fake_run(command: list[str], **kwargs: Any) -> Any:
            captured.update(command=command, env=kwargs["env"])
            return SimpleNamespace(returncode=1, stdout="", stderr="")

        hostile = {"PYTHONPATH": "evil", "PYTHONHOME": "evil", "PIP_INDEX_URL": "evil"}
        with patch.dict(os.environ, hostile), \
                patch.object(setup.subprocess, "run", fake_run):
            setup._diffusers_importable(Path(sys.executable))
        self.assertIn("-I", captured["command"])
        self.assertIn("-B", captured["command"])
        for key in hostile:
            self.assertNotIn(key, captured["env"])

    def test_worker_status_ignores_polluted_pythonpath(self) -> None:
        from modelforge.image.providers.diffusers_provider import (
            DiffusersWorkerProvider,
        )

        provider = DiffusersWorkerProvider(Path(self.temp.name))
        with patch.object(DiffusersWorkerProvider, "_python",
                          lambda _self: sys.executable), \
                patch.dict(os.environ, self.polluted):
            status = asyncio.run(provider.get_status())
        with patch.object(DiffusersWorkerProvider, "_python",
                          lambda _self: sys.executable), \
                patch.dict(os.environ, {"PYTHONPATH": ""}):
            baseline = asyncio.run(provider.get_status())
        self.assertEqual(status["available"], baseline["available"])
        # Worker はファイルパス指定でも起動でき、import 判定まで到達する。
        self.assertNotIn("can't open file", status["detail"])
        self.assertNotIn("No module named", status["detail"])


class TenthHashTests(_EngineTestCase):
    """pip の配布物を SHA-256 で固定する。"""

    def test_every_locked_line_has_sha256(self) -> None:
        for name in ("torch-lock.txt", "diffusers-lock.txt"):
            path = _ROOT / "modelforge" / "engines" / name
            lines = [
                line for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#")
            ]
            self.assertTrue(lines)
            for line in lines:
                self.assertRegex(line, r"==\S+.* --hash=sha256:[0-9a-f]{64}")

    def test_pip_requires_hashes(self) -> None:
        commands: list[list[str]] = []
        python = Path(self.temp.name) / "venv" / "python.exe"
        with patch.object(setup, "diffusers_python", return_value=python), \
                patch.object(setup, "_assert_isolated_python"), \
                patch.object(setup, "_diffusers_importable", return_value=True), \
                patch.object(setup, "_run_pip", commands.append), \
                patch.dict(os.environ, {"MODELFORGE_DIFFUSERS_PYTHON": ""}):
            setup._install_diffusers(self.config)
        self.assertEqual(len(commands), 2)
        for command in commands:
            self.assertIn("--require-hashes", command)


class TenthNetworkRouteTests(_EngineTestCase):
    """実際の取得経路（プロキシと CA）を開示する。"""

    def test_status_reports_masked_proxy_and_ca(self) -> None:
        env = {
            "HTTPS_PROXY": "http://user:secret@proxy.invalid:8080",
            "HTTP_PROXY": "user:secret@proxy.invalid:8080",
            "REQUESTS_CA_BUNDLE": "corp-ca.pem",
        }
        with patch.dict(os.environ, env), \
                patch.object(setup, "diffusers_python", return_value=None):
            route = setup.engine_status(self.config)["network"]
        self.assertIn("proxy.invalid", route["proxies"]["https"])
        self.assertNotIn("secret", str(route))
        self.assertEqual(route["ca_env"]["REQUESTS_CA_BUNDLE"], "corp-ca.pem")

    def test_consent_screen_has_route_and_hash_notice(self) -> None:
        web = _ROOT / "modelforge" / "web"
        html = (web / "index.html").read_text(encoding="utf-8")
        script = (web / "app.js").read_text(encoding="utf-8")
        self.assertIn('id="engineNetworkRoute"', html)
        self.assertIn("SHA-256 を固定", html)
        self.assertIn('getElementById("engineNetworkRoute")', script)


class TenthAbortZoneTests(_EngineTestCase):
    """展開、digest 検証、接続でキャンセルと上限を効かせる。"""

    def _cancel_after_first(self, members: int, kind: str) -> Path:
        """展開の 1 件目の後にキャンセルし、展開先を返す。"""
        archive = Path(self.temp.name) / ("a.zip" if kind == "zip" else "a.tar.gz")
        if kind == "zip":
            with zipfile.ZipFile(archive, "w") as handle:
                for index in range(members):
                    handle.writestr(f"file{index}", b"x")
        else:
            with tarfile.open(archive, "w:gz") as handle:
                for index in range(members):
                    info = tarfile.TarInfo(f"file{index}")
                    info.size = 1
                    handle.addfile(info, io.BytesIO(b"x"))
        dest = Path(self.temp.name) / f"out-{kind}"
        real = setup.check_abort

        def cancel_once_written() -> None:
            if (dest / "file0").exists():
                install_control.request_install_cancel()
            real()

        extract = setup._extract_zip if kind == "zip" else setup._extract_tar
        with install_control.install_session(), \
                patch.object(setup, "check_abort", cancel_once_written):
            with self.assertRaises(install_control.InstallAborted):
                extract(archive, dest)
        return dest

    def test_cancel_stops_zip_extraction(self) -> None:
        dest = self._cancel_after_first(20, "zip")
        self.assertLess(len(list(dest.iterdir())), 20)

    def test_cancel_stops_tar_extraction(self) -> None:
        dest = self._cancel_after_first(20, "tar")
        self.assertLess(len(list(dest.iterdir())), 20)

    def test_member_and_size_limits(self) -> None:
        archive = Path(self.temp.name) / "big.zip"
        with zipfile.ZipFile(archive, "w") as handle:
            for index in range(5):
                handle.writestr(f"file{index}", b"xxxx")
        tar_path = Path(self.temp.name) / "big.tar.gz"
        with tarfile.open(tar_path, "w:gz") as handle:
            info = tarfile.TarInfo("file0")
            info.size = 20
            handle.addfile(info, io.BytesIO(b"x" * 20))
        cases = (
            ("_MAX_ARCHIVE_MEMBERS", 4, setup._extract_zip, archive),
            ("_MAX_EXPANDED_BYTES", 10, setup._extract_zip, archive),
            ("_MAX_EXPANDED_BYTES", 10, setup._extract_tar, tar_path),
        )
        for index, (name, limit, extract, path) in enumerate(cases):
            dest = Path(self.temp.name) / f"limit{index}"
            with self.subTest(limit=name, path=path.name), \
                    patch.object(setup, name, limit, create=True):
                with self.assertRaises(DownloadError):
                    extract(path, dest)
                self.assertEqual(list(dest.iterdir()), [])

    def test_cancel_stops_digest_check_midway(self) -> None:
        # 照合は 1MiB ずつ読むので、複数回に分かれる大きさにする。
        asset, body = self._zip_asset(b"x" * (3 * 1024 * 1024))
        real_sha256 = hashlib.sha256
        updates: list[int] = []

        class CancellingDigest:
            def __init__(self) -> None:
                self.inner = real_sha256()

            def update(self, chunk: bytes) -> None:
                updates.append(len(chunk))
                install_control.request_install_cancel()
                self.inner.update(chunk)

            def hexdigest(self) -> str:
                return self.inner.hexdigest()

        with patch.object(setup, "_resolve_llama_assets",
                          return_value=("b100", [asset])), \
                patch("modelforge.download.http.requests.get",
                      return_value=_Response(body)), \
                patch("modelforge.engines.guards.hashlib.sha256", CancellingDigest), \
                patch.object(setup, "_extract_archive") as extract:
            with self.assertRaises(install_control.InstallAborted):
                setup.install_engines(self.config, consent=True, diffusers=False)
        self.assertEqual(len(updates), 1)
        extract.assert_not_called()

    def test_download_socket_timeout_is_capped(self) -> None:
        asset, _body = self._zip_asset()
        config = replace(
            self.config,
            download=replace(self.config.download, timeout_seconds=600),
        )
        seen: list[int] = []

        def fake_download(*_args: Any, **kwargs: Any) -> None:
            seen.append(kwargs["timeout_seconds"])
            raise DownloadError("stop")

        with patch.object(setup, "_resolve_llama_assets",
                          return_value=("b100", [asset])), \
                patch.object(setup, "download_http", fake_download):
            with self.assertRaises(DownloadError):
                setup._install_llama(config)
        self.assertEqual(seen, [30])

    def test_cancel_during_final_import_check_restores_venv(self) -> None:
        venv = self.engines / "diffusers-venv"
        venv.mkdir(parents=True)
        (venv / "keep.txt").write_text("old", encoding="utf-8")

        def cancel_during_check(_python: Path) -> bool:
            install_control.request_install_cancel()
            return True

        with patch.object(setup, "diffusers_python",
                          return_value=venv / "python.exe"), \
                patch.object(setup, "_assert_isolated_python"), \
                patch.object(setup, "_diffusers_importable", cancel_during_check), \
                patch.object(setup, "_run_pip", lambda _command: None), \
                patch.dict(os.environ, {"MODELFORGE_DIFFUSERS_PYTHON": ""}):
            with self.assertRaises(install_control.InstallAborted):
                setup.install_engines(self.config, consent=True, llama=False)
        self.assertEqual((venv / "keep.txt").read_text(encoding="utf-8"), "old")


class TenthStartRaceTests(unittest.TestCase):
    """受付からスレッド開始までのキャンセルを失わない。"""

    def test_cancel_before_worker_thread_starts(self) -> None:
        from fastapi.testclient import TestClient

        from modelforge.api import app as app_module

        client = TestClient(app_module.create_app())
        html = client.get("/").text
        csrf = html.split('modelforge-env-csrf" content="', 1)[1].split('"')[0]
        accepted: list[bool] = []
        real_to_thread = asyncio.to_thread

        async def cancel_then_run(func: Any, *args: Any, **kwargs: Any) -> Any:
            accepted.append(install_control.request_install_cancel())
            return await real_to_thread(func, *args, **kwargs)

        with patch.object(setup, "_install_llama", return_value={}) as llama, \
                patch.object(setup, "_install_diffusers", return_value={}) as venv, \
                patch.object(app_module.asyncio, "to_thread", cancel_then_run):
            response = client.post(
                "/api/engines/install",
                json={"consent": True},
                headers={"X-ModelForge-Env-Csrf": csrf},
            )
        self.assertEqual(accepted, [True])
        self.assertEqual(response.status_code, 400)
        llama.assert_not_called()
        venv.assert_not_called()
        # 受付は解放され、次の導入を始められる。
        self.assertFalse(setup._INSTALL_LOCK.locked())
        self.assertFalse(install_control.install_running())


class TenthPartialSuccessTests(_EngineTestCase):
    """llama.cpp だけ更新された失敗を隠さない。"""

    def _install_with_diffusers_error(self, error: Exception) -> str:
        with patch.object(setup, "_install_llama", return_value={"tag": "b100"}), \
                patch.object(setup, "_install_diffusers", side_effect=error):
            with self.assertRaises(ConfigError) as caught:
                setup.install_engines(self.config, consent=True)
        return str(caught.exception)

    def test_pip_failure_discloses_llama_update(self) -> None:
        message = self._install_with_diffusers_error(ConfigError("pip failed"))
        self.assertIn("pip failed", message)
        self.assertIn("llama.cpp の更新は完了", message)

    def test_os_error_discloses_llama_update(self) -> None:
        message = self._install_with_diffusers_error(PermissionError("in use"))
        self.assertIn("llama.cpp の更新は完了", message)


class TenthStaleLoadedTests(unittest.TestCase):
    """サーバ停止や再ロード失敗の後に loaded=True を残さない。"""

    def _provider(self) -> Any:
        from modelforge.prompt.providers.llamacpp import LlamaCppPromptProvider

        return LlamaCppPromptProvider("http://127.0.0.1:1/v1", "demo-model")

    def test_status_and_reload_after_server_death(self) -> None:
        import requests

        from modelforge.engines.llama_runtime import get_llama_runtime

        provider = self._provider()
        models = _Response(payload={"data": [{"id": "demo-model"}]})
        runtime = get_llama_runtime()
        with patch.object(runtime, "is_running", return_value=False), \
                patch.object(runtime, "has_managed_process", return_value=False):
            with patch.object(runtime, "server_reachable", return_value=True), \
                    patch("requests.get", return_value=models):
                loaded = asyncio.run(provider.load_model({}))
            self.assertTrue(loaded["loaded"])
            down = patch("requests.get", side_effect=requests.ConnectionError())
            with down:
                status = asyncio.run(provider.get_status())
            self.assertFalse(status["loaded"])
            with down, \
                    patch.object(runtime, "server_reachable", return_value=False), \
                    patch.object(runtime, "ensure_started",
                                 side_effect=ProviderError("start failed")):
                with self.assertRaises(ProviderError):
                    asyncio.run(provider.load_model({}))
        self.assertFalse(provider.loaded)


class TenthRefreshTests(_EngineTestCase):
    """手動更新の連打で Python を起こし続けない。"""

    def test_repeated_refresh_is_throttled(self) -> None:
        calls: list[int] = []

        def check(_python: Path) -> bool:
            calls.append(1)
            return True

        python = Path(self.temp.name) / "python.exe"
        with patch.object(setup, "diffusers_python", return_value=python), \
                patch.object(setup, "_diffusers_importable", check):
            for _ in range(5):
                status = setup.engine_status(self.config, refresh=True)
            self.assertEqual(len(calls), 1)
            # GPU 確認が遅い環境があるので、間引き間隔より新しいことを確かめる。
            self.assertLess(status["diffusers_check_age_seconds"], 10)
            # 間隔を空ければ確認し直す。
            with patch.object(setup, "_REFRESH_MIN_SECONDS", 0, create=True):
                setup.engine_status(self.config, refresh=True)
        self.assertEqual(len(calls), 2)


class TenthLockStateTests(_EngineTestCase):
    """受付の失敗で導入状態を壊さない。"""

    def test_refused_install_keeps_running_session(self) -> None:
        started = threading.Event()
        release = threading.Event()

        def slow_llama(_config: Any) -> dict[str, Any]:
            started.set()
            release.wait(10)
            return {"tag": "b100"}

        with patch.object(setup, "_install_llama", slow_llama), \
                patch.object(setup, "engine_status", return_value={}):
            thread = threading.Thread(
                target=setup.install_engines,
                args=(self.config,),
                kwargs={"consent": True, "diffusers": False},
            )
            thread.start()
            self.assertTrue(started.wait(10))
            with self.assertRaises(ConfigError):
                setup.install_engines(self.config, consent=True)
            self.assertTrue(install_control.install_running())
            release.set()
            thread.join(10)
        self.assertFalse(install_control.install_running())


if __name__ == "__main__":
    unittest.main()
