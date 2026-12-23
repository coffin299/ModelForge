"""再テスト第8回の残件。実モデル・実GPU・実DL・pip は使わない。

WSL など FastAPI が無い環境でもプロセス系テストを回せるよう、
アプリ側の import は各テストの中で行う。
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from modelforge import procutil

_ROOT = Path(__file__).resolve().parents[1]
_ASSET = "llama-b100-bin-win-cpu-x64.zip"
_ASSET_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/b100/{_ASSET}"


class _FakeProcess:
    """停止結果をテストが決める、生存中の疑似 llama-server。"""

    pid = 999_999

    def poll(self) -> None:
        return None


def _no_gpu_snapshot(*_args: object) -> object:
    """GPU が無い状態を返す。"""
    from modelforge.gpu.manager import GpuSnapshot

    return GpuSnapshot(False, None, None, None, None, "test")


class EighthEjectTests(unittest.TestCase):
    """#17 停止失敗の halt 迂回と二重常駐。"""

    def setUp(self) -> None:
        from modelforge.config import load_config
        from modelforge.engines.llama_runtime import LlamaRuntime

        self.temp = tempfile.TemporaryDirectory()
        config = load_config(_ROOT)
        self.config = replace(
            config,
            storage=replace(config.storage, runtime=Path(self.temp.name)),
        )
        self.gguf = Path(self.temp.name) / "model.gguf"
        self.gguf.write_bytes(b"GGUF")
        self.runtime = LlamaRuntime()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _residency(self) -> object:
        from modelforge.gpu.manager import GpuResourceManager
        from modelforge.gpu.residency import ModelResidencyController

        gpu = GpuResourceManager()
        gpu.snapshot = _no_gpu_snapshot  # type: ignore[method-assign]
        return ModelResidencyController(gpu, eject_after_use=True, settle_ms=0)

    def test_stop_failure_keeps_halt_and_retries_on_every_eject(self) -> None:
        from modelforge.errors import GpuError
        from modelforge.prompt.providers import llamacpp

        self.runtime.process = _FakeProcess()  # type: ignore[assignment]
        provider = llamacpp.LlamaCppPromptProvider("http://127.0.0.1:9", "demo")
        provider._was_loaded = True
        provider._managed = True
        residency = self._residency()
        results = [False, False, True]
        calls: list[object] = []

        def fake_kill(process: object, *_args: object) -> bool:
            calls.append(process)
            return results.pop(0)

        async def scenario() -> None:
            residency.remember("llm", provider)
            with self.assertRaises(GpuError):
                await residency.finish("llm", provider)
            # 失敗が続く間は、手動 eject でも停止を再試行して halt を保つ。
            with self.assertRaises(GpuError):
                await residency.eject_all()
            self.assertTrue(residency.status()["halted"])
            self.assertEqual(residency.status()["loaded_roles"], ["llm"])
            events = await residency.eject_all()
            self.assertTrue(all(item["ejected"] for item in events))
            self.assertFalse(residency.status()["halted"])

        with patch.object(llamacpp, "get_llama_runtime", lambda: self.runtime):
            with patch(
                "modelforge.engines.llama_runtime.kill_process_tree",
                fake_kill,
            ):
                asyncio.run(scenario())
        self.assertEqual(len(calls), 3)
        self.assertIsNone(self.runtime.process)

    def test_fresh_provider_does_not_claim_ejected_while_server_survives(self) -> None:
        from modelforge.prompt.providers import llamacpp

        self.runtime.process = _FakeProcess()  # type: ignore[assignment]
        provider = llamacpp.LlamaCppPromptProvider("http://127.0.0.1:9", "demo")
        with patch.object(llamacpp, "get_llama_runtime", lambda: self.runtime):
            with patch(
                "modelforge.engines.llama_runtime.kill_process_tree",
                lambda *_args: False,
            ):
                result = asyncio.run(provider.unload_model())
        self.assertFalse(result["ejected"])
        self.assertNotEqual(result.get("unload_kind"), "not_loaded")
        self.assertIsNotNone(self.runtime.process)

    def test_model_switch_does_not_start_when_stop_fails(self) -> None:
        from modelforge.errors import ProviderError

        self.runtime.process = _FakeProcess()  # type: ignore[assignment]
        self.runtime.model_path = "other.gguf"
        with patch.object(self.runtime, "server_reachable", return_value=False), \
                patch.object(self.runtime, "discover_executable",
                             return_value=Path("llama-server")), \
                patch("modelforge.engines.llama_runtime.kill_process_tree",
                      lambda *_args: False), \
                patch("modelforge.engines.llama_runtime.subprocess.Popen") as popen:
            with self.assertRaises(ProviderError):
                self.runtime.ensure_started(
                    self.config, str(self.gguf), "http://127.0.0.1:8080/v1"
                )
        popen.assert_not_called()
        self.assertIsNotNone(self.runtime.process)

    def test_concurrent_start_spawns_only_one_server(self) -> None:
        spawned: list[object] = []

        def fake_popen(*_args: object, **_kwargs: object) -> _FakeProcess:
            # 競合窓を広げ、ロックが無ければ 2 回起動するようにする。
            time.sleep(0.2)
            process = _FakeProcess()
            spawned.append(process)
            return process

        preferred = "http://127.0.0.1:8080/v1"

        def reachable(url: str, *_args: object, **_kwargs: object) -> bool:
            return bool(spawned) and url == self.runtime.base_url

        errors: list[Exception] = []

        def start() -> None:
            try:
                self.runtime.ensure_started(self.config, str(self.gguf), preferred)
            except Exception as exc:  # noqa: BLE001 - スレッド内の失敗を集める。
                errors.append(exc)

        with patch.object(self.runtime, "server_reachable", reachable), \
                patch.object(self.runtime, "discover_executable",
                             return_value=Path("llama-server")), \
                patch("modelforge.engines.llama_runtime._gpu_available",
                      return_value=False), \
                patch("modelforge.engines.llama_runtime._free_port",
                      return_value=18080), \
                patch("modelforge.engines.llama_runtime.attach_process_group"), \
                patch("modelforge.engines.llama_runtime.subprocess.Popen", fake_popen):
            threads = [threading.Thread(target=start) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(10)
        self.assertEqual(errors, [])
        self.assertEqual(len(spawned), 1)
        with patch("modelforge.engines.llama_runtime.kill_process_tree",
                   lambda *_args: True):
            self.assertTrue(self.runtime.stop())

    def test_stop_before_start_cancels_pending_load(self) -> None:
        from modelforge.errors import ProviderError

        ticket = self.runtime.start_ticket()
        self.assertTrue(self.runtime.stop())
        with patch("modelforge.engines.llama_runtime.subprocess.Popen") as popen:
            with self.assertRaises(ProviderError):
                self.runtime.ensure_started(
                    self.config,
                    str(self.gguf),
                    "http://127.0.0.1:8080/v1",
                    ticket,
                )
        popen.assert_not_called()

    def test_diffusers_unload_is_not_ejected_while_job_runs(self) -> None:
        from modelforge.image.providers import diffusers_provider

        release = threading.Event()

        def fake_job(job_id: str, *_args: object) -> subprocess.CompletedProcess:
            release.wait(10)
            payload = json.dumps({"job_id": job_id, "status": "completed"})
            return subprocess.CompletedProcess([], 0, payload, "")

        output = Path(self.temp.name)
        provider_class = diffusers_provider.DiffusersWorkerProvider

        async def scenario() -> tuple[dict, dict]:
            job = asyncio.create_task(
                provider_class(output).generate({"job_id": f"job_{uuid4().hex}"})
            )
            await asyncio.sleep(0.1)
            during = await provider_class(output).unload_model()
            release.set()
            await job
            after = await provider_class(output).unload_model()
            return during, after

        with patch.object(diffusers_provider, "run_worker_job", fake_job), \
                patch.object(provider_class, "_python", lambda self: sys.executable), \
                patch.object(provider_class, "_worker_env", lambda self: {}):
            during, after = asyncio.run(scenario())
        self.assertFalse(during["ejected"])
        self.assertTrue(after["ejected"])

    def test_diffusers_task_cancel_reaches_worker_thread(self) -> None:
        from modelforge.image.providers import diffusers_provider

        seen = threading.Event()

        def fake_job(*args: object) -> subprocess.CompletedProcess:
            cancel_event = args[-1]
            if cancel_event.wait(5):
                seen.set()
            return subprocess.CompletedProcess([], 1, "", "cancelled")

        output = Path(self.temp.name)
        provider_class = diffusers_provider.DiffusersWorkerProvider

        async def scenario() -> dict:
            job = asyncio.create_task(
                provider_class(output).generate({"job_id": f"job_{uuid4().hex}"})
            )
            await asyncio.sleep(0.1)
            job.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await job
            return await provider_class(output).unload_model()

        with patch.object(diffusers_provider, "run_worker_job", fake_job), \
                patch.object(provider_class, "_python", lambda self: sys.executable), \
                patch.object(provider_class, "_worker_env", lambda self: {}):
            result = asyncio.run(scenario())
        self.assertTrue(seen.is_set())
        self.assertTrue(result["ejected"])

    def test_diffusers_load_does_not_claim_resident_model(self) -> None:
        from modelforge.image.providers.diffusers_provider import DiffusersWorkerProvider

        async def available(_self: object) -> dict:
            return {"available": True}

        with patch.object(DiffusersWorkerProvider, "get_status", available):
            result = asyncio.run(
                DiffusersWorkerProvider(Path(self.temp.name)).load_model()
            )
        self.assertFalse(result["loaded"])

    def test_foreign_404_server_is_not_treated_as_llm(self) -> None:
        with patch(
            "modelforge.engines.llama_runtime.requests.get",
            return_value=_Response(status=404),
        ):
            self.assertFalse(self.runtime.server_reachable("http://127.0.0.1:8080/v1"))

    def test_env_executables_follow_same_rules_as_gui(self) -> None:
        from modelforge.engines.llama_runtime import diffusers_python

        fake = Path(self.temp.name) / "not-llama.exe"
        fake.write_bytes(b"x")
        with patch.dict(os.environ, {"MODELFORGE_LLAMA_SERVER": str(fake)}):
            self.assertIsNone(self.runtime.discover_executable(self.config))
        main = _ROOT / "runtime" / f"eighth_{uuid4().hex}" / ".venv" / "python.exe"
        main.parent.mkdir(parents=True, exist_ok=True)
        main.write_bytes(b"x")
        try:
            config = replace(self.config, root=main.parents[1])
            with patch.dict(os.environ, {"MODELFORGE_DIFFUSERS_PYTHON": str(main)}):
                self.assertIsNone(diffusers_python(config))
        finally:
            main.unlink()
            main.parent.rmdir()
            main.parents[1].rmdir()


class _Response:
    """requests.Response の代わり。"""

    def __init__(
        self,
        status: int = 200,
        body: bytes = b"",
        payload: object = None,
        location: str = "",
    ) -> None:
        self.status_code = status
        self.body = body
        self.payload = payload
        self.headers = {"Location": location} if location else {}

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def close(self) -> None:
        return None

    def json(self) -> object:
        if self.payload is None:
            raise ValueError("no json")
        return self.payload

    def raise_for_status(self) -> None:
        import requests

        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def iter_content(self, chunk_size: int = 1) -> list[bytes]:
        return [self.body]


class EighthDownloadTests(unittest.TestCase):
    """#17 取得元、digest、サイズ、タグ、pip の固定。"""

    def setUp(self) -> None:
        from modelforge.config import load_config

        self.temp = tempfile.TemporaryDirectory()
        config = load_config(_ROOT)
        self.config = replace(
            config,
            storage=replace(config.storage, runtime=Path(self.temp.name)),
            download=replace(config.download, retries=1),
        )
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as handle:
            handle.writestr("llama-server.exe", b"fake")
        self.zip_bytes = buffer.getvalue()
        self.requested: list[str] = []

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _install(
        self,
        *,
        body: str = "Nightly build: b100",
        url: str = _ASSET_URL,
        digest: str | None = None,
        size: int | None = None,
        downloads: dict[str, _Response] | None = None,
    ) -> dict:
        from modelforge.engines import setup

        asset = {
            "name": _ASSET,
            "browser_download_url": url,
            "digest": digest
            or "sha256:" + hashlib.sha256(self.zip_bytes).hexdigest(),
            "size": size or len(self.zip_bytes),
        }
        routes = downloads or {}

        def fake_get(target: str, **_kwargs: object) -> _Response:
            self.requested.append(target)
            if target.endswith("/releases/latest"):
                return _Response(payload={"body": body})
            if "/releases/tags/" in target:
                return _Response(payload={"tag_name": "b100", "assets": [asset]})
            return routes.get(target, _Response(body=self.zip_bytes))

        with patch("requests.get", fake_get), \
                patch.object(setup.platform, "system", return_value="Windows"), \
                patch.object(setup.platform, "machine", return_value="AMD64"), \
                patch("modelforge.gpu.manager.GpuResourceManager.snapshot",
                      _no_gpu_snapshot), \
                patch.dict(os.environ, {"MODELFORGE_LLAMA_SERVER": ""}):
            return setup._install_llama(self.config)

    def _extracted(self) -> list[Path]:
        return list(Path(self.temp.name).rglob("llama-server.exe"))

    def test_real_release_format_installs_with_checked_redirect(self) -> None:
        cdn = "https://release-assets.githubusercontent.com/asset"
        result = self._install(
            body="## Assets\r\n\r\n**Nightly build:** b100\r\n",
            downloads={
                _ASSET_URL: _Response(status=302, location=cdn),
                cdn: _Response(body=self.zip_bytes),
            },
        )
        self.assertEqual(result["tag"], "b100")
        self.assertEqual(len(self._extracted()), 1)

    def test_markdown_link_release_format_installs(self) -> None:
        # 2026-12 時点の latest は、タグを Markdown リンクで書く。
        result = self._install(
            body=(
                "**Nightly build:** [b100]"
                "(https://github.com/ggml-org/llama.cpp/releases/tag/b100)\r\n"
            )
        )
        self.assertEqual(result["tag"], "b100")
        self.assertEqual(len(self._extracted()), 1)

    def test_internal_download_url_is_never_requested(self) -> None:
        from modelforge.errors import DownloadError

        internal = "http://169.254.169.254/latest/meta-data"
        with self.assertRaises(DownloadError):
            self._install(url=internal)
        self.assertNotIn(internal, self.requested)

    def test_redirect_to_internal_address_is_rejected(self) -> None:
        from modelforge.errors import DownloadError

        internal = "https://127.0.0.1/payload.zip"
        with self.assertRaises(DownloadError):
            self._install(
                downloads={_ASSET_URL: _Response(status=302, location=internal)}
            )
        self.assertNotIn(internal, self.requested)
        self.assertEqual(self._extracted(), [])

    def test_digest_mismatch_is_not_extracted(self) -> None:
        from modelforge.errors import DownloadError

        with self.assertRaises(DownloadError):
            self._install(digest="sha256:" + "0" * 64)
        self.assertEqual(self._extracted(), [])
        self.assertEqual(list(Path(self.temp.name).rglob(_ASSET)), [])

    def test_oversized_body_is_rejected(self) -> None:
        from modelforge.errors import DownloadError

        with self.assertRaises(DownloadError):
            self._install(size=len(self.zip_bytes) - 1)
        self.assertEqual(self._extracted(), [])

    def test_traversal_tag_is_rejected_before_any_tag_request(self) -> None:
        from modelforge.errors import DownloadError

        with self.assertRaises(DownloadError):
            self._install(body="Nightly build: ../../../../evil")
        self.assertFalse(any("/releases/tags/" in url for url in self.requested))

    def test_lookalike_and_userinfo_hosts_are_rejected(self) -> None:
        from modelforge.engines.guards import validate_download_url
        from modelforge.errors import DownloadError

        for url in (
            "https://github.com.evil.example/a.zip",
            "https://github.com@169.254.169.254/a.zip",
            "http://github.com/a.zip",
            "https://github.com:8443/a.zip",
        ):
            with self.subTest(url=url), self.assertRaises(DownloadError):
                validate_download_url(url)

    def test_concurrent_install_is_refused(self) -> None:
        from modelforge.engines import setup
        from modelforge.errors import ConfigError

        self.assertTrue(setup._INSTALL_LOCK.acquire(blocking=False))
        try:
            with patch.object(setup, "_install_llama", return_value={}), \
                    patch.object(setup, "engine_status", return_value={}):
                with self.assertRaises(ConfigError):
                    setup.install_engines(self.config, consent=True, diffusers=False)
        finally:
            setup._INSTALL_LOCK.release()

    def _run_diffusers_install(self, override: str) -> list[list[str]]:
        from modelforge.engines import setup

        commands: list[list[str]] = []
        python = Path(self.temp.name) / "venv" / "python.exe"
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_bytes(b"x")
        with patch.object(setup, "diffusers_python", return_value=python), \
                patch.object(setup, "_assert_isolated_python"), \
                patch.object(setup, "_diffusers_importable", return_value=True), \
                patch.object(setup, "_run_pip", commands.append), \
                patch("modelforge.gpu.manager.GpuResourceManager.snapshot",
                      _no_gpu_snapshot), \
                patch.dict(os.environ, {"MODELFORGE_DIFFUSERS_PYTHON": override}):
            setup._install_diffusers(self.config)
        return commands

    def test_pip_packages_are_pinned(self) -> None:
        commands = self._run_diffusers_install("")
        packages = [
            arg
            for command in commands
            for arg in command[command.index("install") + 1:]
            if not arg.startswith(("-", "https://"))
        ]
        # 要求ファイルで指定した分も、同じ固定条件で確認する。
        for command in commands:
            for arg in command:
                if not arg.startswith("--requirement="):
                    continue
                text = Path(arg.split("=", 1)[1]).read_text(encoding="utf-8")
                packages.extend(
                    line for line in text.splitlines()
                    if line.strip() and not line.startswith("#")
                )
        self.assertTrue(packages)
        self.assertTrue(all("==" in item for item in packages), packages)

    def test_user_specified_python_is_not_modified(self) -> None:
        self.assertEqual(self._run_diffusers_install("user-python"), [])

    def test_consent_screen_shows_source_license_and_size(self) -> None:
        index = (_ROOT / "modelforge" / "web" / "index.html").read_text(
            encoding="utf-8"
        )
        for text in (
            "github.com/ggml-org/llama.cpp",
            "MIT License",
            "BSD-3-Clause",
            "Apache-2.0",
            "約 2.5GB",
        ):
            self.assertIn(text, index)


class EighthWorkerInputTests(unittest.TestCase):
    """Diffusers Worker の入力上限と LoRA の適用。"""

    def test_out_of_range_size_is_rejected(self) -> None:
        from modelforge.workers.diffusers_worker import generate_image

        with self.assertRaisesRegex(RuntimeError, "width"):
            generate_image({"width": 100_000, "output_path": "x.png"})

    def test_lora_weights_are_applied_per_adapter(self) -> None:
        from modelforge.workers.diffusers_worker import apply_loras

        class FakePipe:
            def __init__(self) -> None:
                self.names: list[str] = []
                self.weights: list[float] = []

            def load_lora_weights(self, *_args: object, **kwargs: object) -> None:
                self.names.append(str(kwargs["adapter_name"]))

            def get_list_adapters(self) -> dict:
                return {"unet": list(self.names)}

            def set_adapters(self, names: list, adapter_weights: list) -> None:
                self.weights = list(adapter_weights)

        with tempfile.TemporaryDirectory() as tmp:
            lora = Path(tmp) / "a.safetensors"
            lora.write_bytes(b"x")
            pipe = FakePipe()
            apply_loras(
                pipe,
                [{"path": str(lora), "weight": 0}, {"path": str(lora), "weight": 0.5}],
            )
        self.assertEqual(pipe.weights, [0.0, 0.5])


class EighthUrlMaskTests(unittest.TestCase):
    """#16 クエリとフラグメントの資格情報。"""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.env_path = Path(self.temp.name) / ".env"
        self.env_patch = patch.dict(
            os.environ, {"MODELFORGE_ENV_FILE": str(self.env_path)}
        )
        self.env_patch.start()
        os.environ.pop("MODELFORGE_LLM_BASE_URL", None)

    def tearDown(self) -> None:
        self.env_patch.stop()
        self.temp.cleanup()

    def _value(self) -> str:
        from modelforge.config import load_config
        from modelforge.env_settings import public_env_status

        status = public_env_status(load_config(_ROOT))
        field = next(
            item
            for item in status["fields"]
            if item["key"] == "MODELFORGE_LLM_BASE_URL"
        )
        return field["value"]

    def test_query_and_fragment_secrets_are_masked_and_kept(self) -> None:
        from modelforge.config import load_config
        from modelforge.env_settings import save_env_settings

        original = (
            "http://127.0.0.1:8080/v1?api_key=QSECRET&token=TSECRET"
            "#access_token=FSECRET"
        )
        config = load_config(_ROOT)
        save_env_settings(config, {"MODELFORGE_LLM_BASE_URL": original})
        shown = self._value()
        for secret in ("QSECRET", "TSECRET", "FSECRET"):
            self.assertNotIn(secret, shown)
        save_env_settings(config, {"MODELFORGE_LLM_BASE_URL": shown})
        self.assertIn(original, self.env_path.read_text(encoding="utf-8"))

    def test_edited_masked_url_is_not_saved(self) -> None:
        from modelforge.config import load_config
        from modelforge.env_settings import save_env_settings
        from modelforge.errors import ConfigError

        config = load_config(_ROOT)
        save_env_settings(
            config, {"MODELFORGE_LLM_BASE_URL": "http://h:1/v1?key=S"}
        )
        with self.assertRaises(ConfigError):
            save_env_settings(
                config, {"MODELFORGE_LLM_BASE_URL": "http://h:2/v1?key=***"}
            )

    def test_handwritten_invalid_port_does_not_break_status(self) -> None:
        self.env_path.write_text(
            "MODELFORGE_LLM_BASE_URL=http://u:PWSECRET@127.0.0.1:abc/v1\n",
            encoding="utf-8",
        )
        self.assertNotIn("PWSECRET", self._value())

    def test_token_only_userinfo_and_error_text_are_redacted(self) -> None:
        from modelforge.urlmask import mask_url_credentials, redact_text

        self.assertNotIn("TOKEN1", mask_url_credentials("https://TOKEN1@host/v1"))
        text = redact_text(
            "Max retries exceeded with url: /v1/models?api_key=TOKEN2 (x)"
        )
        self.assertNotIn("TOKEN2", text)


class EighthProcessTests(unittest.TestCase):
    """#7 追跡窓と subreaper の競合。"""

    def _adopted(self, closed_tick: str | None, born: str) -> list[int]:
        process = SimpleNamespace(
            pid=100,
            poll=lambda: 0,
            _mf_group_id=100,
            _mf_seen_pids={100},
            _mf_seen_starts={100: "50"},
            _mf_attach_start="50",
            _mf_closed_tick=closed_tick,
        )
        fake_os = SimpleNamespace(name="posix", getpid=lambda: 4242)
        with patch.object(procutil, "os", fake_os), \
                patch.object(procutil, "_proc_pid_parents",
                             return_value=[(999, 4242)]), \
                patch.object(procutil, "_posix_state",
                             lambda pid: "S" if pid == 999 else None), \
                patch.object(procutil, "_posix_starttime",
                             lambda pid: born if pid == 999 else None), \
                patch.object(procutil, "_posix_group_members", return_value=[]), \
                patch.object(procutil, "_posix_session_members", return_value=[]), \
                patch.object(procutil, "_cgroup_member_pids", return_value=[]), \
                patch.object(procutil, "_protected_popen_pids", return_value=set()), \
                patch.object(procutil, "_pid_alive", return_value=True):
            return procutil._adopted_worker_pids(process)

    def test_orphan_is_found_after_parent_and_intermediate_are_reaped(self) -> None:
        # 親も中間も回収済みで /proc に無くても、付け替え孫を数える。
        self.assertEqual(self._adopted(None, "60"), [999])

    def test_orphan_born_after_confirmed_stop_is_ignored(self) -> None:
        self.assertEqual(self._adopted("80", "90"), [])
        self.assertEqual(self._adopted("80", "70"), [999])


@unittest.skipUnless(
    sys.platform.startswith("linux"), "subreaper は Linux で確認する"
)
class EighthLinuxProcessTests(unittest.TestCase):
    """#7 実プロセスでの確認。"""

    @staticmethod
    def _subreaper_state() -> int:
        import ctypes

        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        value = ctypes.c_int(-1)
        # PR_GET_CHILD_SUBREAPER = 37。
        libc.prctl(37, ctypes.byref(value), 0, 0, 0)
        return value.value

    def test_subreaper_is_armed_before_popen_and_released_later(self) -> None:
        import ctypes

        ctypes.CDLL("libc.so.6").prctl(36, 0, 0, 0, 0)
        procutil._SUBREAPER_ON = False
        procutil.process_group_kwargs()
        self.assertEqual(self._subreaper_state(), 1)
        # 起動直後の解除要求では外さない。
        procutil._maybe_disable_subreaper()
        self.assertEqual(self._subreaper_state(), 1)
        deadline = time.time() + 10
        while time.time() < deadline and self._subreaper_state() == 1:
            time.sleep(0.2)
        self.assertEqual(self._subreaper_state(), 0)

    def test_consecutive_double_forks_are_never_reported_stopped(self) -> None:
        for _ in range(10):
            self.assertFalse(self._double_fork_false_report())

    def _double_fork_false_report(self) -> bool:
        marker = Path(tempfile.gettempdir()) / f"mf_eighth_{uuid4().hex}"
        grandchild = (
            "import os, signal, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "os.setsid()\n"
            f"open(r'{marker}', 'w').write(str(os.getpid()))\n"
            "time.sleep(20)\n"
        )
        # 親は待たずに終わり、監視より先に回収される条件にする。
        parent = (
            "import os\n"
            "if os.fork() == 0:\n"
            "    os.setsid()\n"
            "    if os.fork() == 0:\n"
            f"        exec({grandchild!r})\n"
            "    os._exit(0)\n"
        )
        process = subprocess.Popen(
            [sys.executable, "-c", parent],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            **procutil.process_group_kwargs(),
        )
        procutil.attach_process_group(process)
        child = 0
        try:
            process.wait(timeout=10)
            for _ in range(200):
                if marker.is_file() and marker.read_text().strip():
                    child = int(marker.read_text().strip())
                    break
                time.sleep(0.02)
            self.assertGreater(child, 0)
            reported = procutil.process_group_stopped(process)
            false_report = reported and procutil._pid_alive(child)
            stopped = procutil.request_cancel(process)
            return false_report or (stopped and procutil._pid_alive(child))
        finally:
            if child and procutil._pid_alive(child):
                os.kill(child, signal.SIGKILL)
            process.stdout.close()
            process.stderr.close()
            marker.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
