"""再テスト第3回の残件。実モデル・実GPU・実Blenderは使わない。"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from modelforge.api.app import create_app
from modelforge.character.service import CharacterService
from modelforge.config import load_config
from modelforge.db.store import Database
from modelforge.errors import GpuError, ProviderError, StorageError
from modelforge.gpu.manager import GpuResourceManager, GpuSnapshot
from modelforge.gpu.residency import ModelResidencyController
from modelforge.image.generation import GenerationManager
from modelforge.image.providers.comfyui import ComfyUIImageProvider
from modelforge.image.providers.forge import ForgeImageProvider
from modelforge.lora.service import LoraService
from modelforge.procutil import (
    attach_process_group,
    kill_process_tree,
    process_group_kwargs,
    process_group_stopped,
    request_cancel,
    wait_process,
)
from modelforge.prompt.providers.llamacpp import LlamaCppPromptProvider
from modelforge.storage import ensure_storage_dirs
from modelforge.threed.providers.worker import cancel_worker, run_worker_job
from modelforge.ui_prefs import load_ui_prefs, prefs_path, save_ui_prefs
from tests.samples import write_solid_png

_ROOT = Path(__file__).resolve().parents[1]


def _gpu_snapshot(used_mb: int = 4000) -> GpuSnapshot:
    """実測できる GPU がある前提のスタブ。"""
    return GpuSnapshot(True, "gpu", 8000, used_mb, 8000 - used_mb, "nvidia-smi")


def _pid_alive(pid: int) -> bool:
    """指定 PID が生きているかを返す。"""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        exit_code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
        ctypes.windll.kernel32.CloseHandle(handle)
        # STILL_ACTIVE は 259。
        return int(exit_code.value) == 259
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class ThirdGpuHaltTests(unittest.TestCase):
    """#7 未ロード finish / settle / 二重 finish / eject_all。"""

    def setUp(self) -> None:
        self.config = load_config(_ROOT)
        ensure_storage_dirs(self.config)
        self.db = Database(self.config.storage.runtime / f"third7_{uuid4().hex}.sqlite3")
        self.gpu = GpuResourceManager(allow_unknown=True)
        self.characters = CharacterService(self.db, self.config)
        self.loras = LoraService(self.db, self.config)

    def test_not_loaded_finish_does_not_halt_on_real_gpu_stub(self) -> None:
        residency = ModelResidencyController(self.gpu, eject_after_use=True, settle_ms=0)
        self.gpu.snapshot = lambda: _gpu_snapshot()  # type: ignore[method-assign]

        class NeverLoaded:
            async def unload_model(self) -> dict:
                return {
                    "provider_id": "forge",
                    "loaded": False,
                    "ejected": True,
                    "not_loaded": True,
                    "unload_kind": "not_loaded",
                }

        result = asyncio.run(residency.finish("image", NeverLoaded()))
        self.assertTrue(result["ejected"])
        self.assertEqual(result["vram_check"], "not_loaded")
        self.assertFalse(residency.status()["halted"])
        asyncio.run(residency.prepare("llm"))
        asyncio.run(residency.finish("llm", owner_token=residency._owner_token))

    def test_loaded_unchanged_vram_still_halts(self) -> None:
        residency = ModelResidencyController(self.gpu, eject_after_use=True, settle_ms=0)

        class Loaded:
            async def unload_model(self) -> dict:
                return {"provider_id": "forge", "loaded": False, "ejected": True}

        provider = Loaded()
        self.gpu.snapshot = lambda: _gpu_snapshot()  # type: ignore[method-assign]
        residency.remember("image", provider)
        residency._loaded_used_mb["image"] = 4000
        with self.assertRaises(GpuError):
            asyncio.run(residency.finish("image", provider))
        self.assertTrue(residency.status()["halted"])

    def test_settle_reverify_restores_ejected(self) -> None:
        residency = ModelResidencyController(self.gpu, eject_after_use=True, settle_ms=0)
        snapshots = [
            _gpu_snapshot(5000),
            _gpu_snapshot(5000),
            _gpu_snapshot(3000),
        ]

        def fake_snapshot() -> GpuSnapshot:
            return snapshots.pop(0) if snapshots else _gpu_snapshot(3000)

        class Loaded:
            async def unload_model(self) -> dict:
                return {"provider_id": "forge", "loaded": False, "ejected": True}

        self.gpu.snapshot = fake_snapshot  # type: ignore[method-assign]
        residency.remember("image", Loaded())
        residency._loaded_used_mb["image"] = 5000
        result = asyncio.run(residency.finish("image", Loaded()))
        self.assertTrue(result["ejected"])
        self.assertEqual(result["vram_check"], "decreased")
        self.assertFalse(residency.status()["halted"])

    def test_double_finish_with_provider_is_idempotent(self) -> None:
        residency = ModelResidencyController(self.gpu, eject_after_use=True, settle_ms=0)
        calls = {"count": 0}

        class Once:
            # 実 GPU を使わない代役なので、VRAM の実測確認をしない。
            uses_local_vram = False

            async def unload_model(self) -> dict:
                calls["count"] += 1
                return {
                    "provider_id": "fake",
                    "loaded": False,
                    "ejected": True,
                }

        provider = Once()
        asyncio.run(residency.prepare("image"))
        first = asyncio.run(
            residency.finish("image", provider, owner_token=residency._owner_token)
        )
        second = asyncio.run(residency.finish("image", provider))
        self.assertEqual(calls["count"], 1)
        self.assertEqual(first["ejected"], second["ejected"])
        self.assertFalse(residency.status()["halted"])
        self.assertEqual(residency.loaded_roles(), [])

    def test_eject_all_waits_during_prepare_gap(self) -> None:
        residency = ModelResidencyController(self.gpu, eject_after_use=True, settle_ms=0)

        class Resident:
            # 実 GPU を使わない代役なので、VRAM の実測確認をしない。
            uses_local_vram = False

            def __init__(self) -> None:
                self.loaded = True
                self.unloads = 0

            async def unload_model(self) -> dict:
                self.unloads += 1
                self.loaded = False
                return {"provider_id": "fake", "loaded": False, "ejected": True}

        provider = Resident()

        async def scenario() -> None:
            await residency.prepare("image")
            residency.remember("image", provider)
            started = asyncio.Event()

            async def delayed_eject() -> list:
                started.set()
                return await residency.eject_all()

            task = asyncio.create_task(delayed_eject())
            await started.wait()
            await asyncio.sleep(0.05)
            # prepare 中は並行 unload しない。
            self.assertTrue(provider.loaded)
            self.assertEqual(provider.unloads, 0)
            await residency.finish("image", provider, owner_token=residency._owner_token)
            await task

        asyncio.run(scenario())
        self.assertFalse(provider.loaded)

    def test_forge_unavailable_then_next_job_runs(self) -> None:
        generation = GenerationManager(
            self.config,
            self.db,
            self.gpu,
            self.characters,
            self.loras,
        )
        self.gpu.snapshot = lambda: _gpu_snapshot()  # type: ignore[method-assign]
        generation.residency.gpu.snapshot = self.gpu.snapshot  # type: ignore[method-assign]
        with self.assertRaises(ProviderError):
            asyncio.run(
                generation.generate_now(
                    {"provider_id": "forge", "positive_prompt": "no-server"}
                )
            )
        self.assertFalse(generation.residency.status()["halted"])
        result = asyncio.run(
            generation.generate_now(
                {"provider_id": "fake", "positive_prompt": "after-fail"}
            )
        )
        self.assertEqual(result["status"], "completed")

    def test_llama_unavailable_unload_is_not_loaded(self) -> None:
        provider = LlamaCppPromptProvider("http://127.0.0.1:9", "demo")
        with self.assertRaises(ProviderError):
            asyncio.run(provider.load_model({}))
        result = asyncio.run(provider.unload_model())
        self.assertTrue(result.get("not_loaded"))
        residency = ModelResidencyController(self.gpu, eject_after_use=True, settle_ms=0)
        self.gpu.snapshot = lambda: _gpu_snapshot()  # type: ignore[method-assign]
        event = asyncio.run(residency.finish("llm", provider))
        self.assertEqual(event["vram_check"], "not_loaded")
        self.assertFalse(residency.status()["halted"])

    def test_forge_and_comfy_never_loaded_unload(self) -> None:
        forge = ForgeImageProvider("http://127.0.0.1:9", self.config.storage.generated)
        comfy = ComfyUIImageProvider("http://127.0.0.1:9", self.config.storage.generated)
        forge_result = asyncio.run(forge.unload_model())
        comfy_result = asyncio.run(comfy.unload_model())
        self.assertTrue(forge_result.get("not_loaded"))
        self.assertTrue(comfy_result.get("not_loaded"))

    def test_cancel_before_load_does_not_halt(self) -> None:
        generation = GenerationManager(
            self.config,
            self.db,
            self.gpu,
            self.characters,
            self.loras,
        )
        self.gpu.snapshot = lambda: _gpu_snapshot()  # type: ignore[method-assign]
        job_id = f"job_{uuid4().hex}"
        self.db.insert_job(job_id, "image", "fake", {"job_id": job_id})
        generation.jobs.request_cancel(job_id)
        with patch.object(
            ComfyUIImageProvider,
            "get_status",
            return_value={"provider_id": "comfyui", "available": True},
        ):
            with self.assertRaises(ProviderError):
                asyncio.run(
                    generation.generate_now(
                        {
                            "job_id": job_id,
                            "provider_id": "comfyui",
                            "positive_prompt": "cancel-before-load",
                        }
                    )
                )
        self.assertFalse(generation.residency.status()["halted"])


class ThirdCancelTests(unittest.TestCase):
    """#7 子プロセス残存と実行中キャンセル。"""

    def test_parent_death_kills_sigterm_ignoring_child(self) -> None:
        marker = _ROOT / "runtime" / f"child_{uuid4().hex}.pid"
        marker.parent.mkdir(parents=True, exist_ok=True)
        child_code = (
            "import signal, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "getattr(signal, 'SIGBREAK', None) and "
            "signal.signal(signal.SIGBREAK, signal.SIG_IGN)\n"
            "time.sleep(60)\n"
        )
        parent_code = (
            "import subprocess, sys, time\n"
            f"child = subprocess.Popen([sys.executable, '-c', {child_code!r}])\n"
            f"open(r'{marker}', 'w', encoding='utf-8').write(str(child.pid))\n"
            "time.sleep(60)\n"
        )
        process = subprocess.Popen(
            [sys.executable, "-c", parent_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            **process_group_kwargs(),
        )
        attach_process_group(process)
        child_pid = 0
        try:
            for _ in range(50):
                if marker.is_file() and marker.read_text(encoding="utf-8").strip():
                    child_pid = int(marker.read_text(encoding="utf-8").strip())
                    break
                time.sleep(0.1)
            self.assertGreater(child_pid, 0)
            # 親だけ止めて、子がパイプと GPU 相当の生存を残す状況を作る。
            process.terminate()
            process.wait(timeout=5)
            self.assertTrue(_pid_alive(child_pid))
            kill_process_tree(process)
            deadline = time.time() + 5
            while time.time() < deadline and _pid_alive(child_pid):
                time.sleep(0.05)
            self.assertFalse(_pid_alive(child_pid))
            self.assertTrue(process_group_stopped(process))
        finally:
            if process.stdout:
                process.stdout.close()
            if process.stderr:
                process.stderr.close()
            if process.poll() is None:
                kill_process_tree(process, grace_seconds=0)
            if child_pid and _pid_alive(child_pid):
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(child_pid), "/F"],
                        capture_output=True,
                        check=False,
                    )
                else:
                    os.kill(child_pid, signal.SIGKILL)
            if marker.exists():
                marker.unlink()

    def test_inflight_worker_cancel_releases_quickly(self) -> None:
        script = (
            "import signal, sys, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "time.sleep(30)\n"
        )
        job_id = f"worker_{uuid4().hex}"
        error: list[BaseException] = []

        def runner() -> None:
            try:
                run_worker_job(
                    job_id,
                    sys.executable,
                    ["-c", script],
                    None,
                    30,
                )
            except BaseException as exc:  # noqa: BLE001 - キャンセル例外を回収する
                error.append(exc)

        thread = threading.Thread(target=runner)
        thread.start()
        started = time.time()
        stopped = False
        for _ in range(50):
            if cancel_worker(job_id) or error:
                stopped = True
                break
            time.sleep(0.05)
        thread.join(timeout=8)
        elapsed = time.time() - started
        self.assertFalse(thread.is_alive())
        self.assertLess(elapsed, 8)
        self.assertTrue(error)
        self.assertTrue(stopped)

    def test_cancel_worker_false_when_missing(self) -> None:
        self.assertFalse(cancel_worker(f"missing_{uuid4().hex}"))

    def test_concurrent_communicate_does_not_raise_bad_fd(self) -> None:
        process = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(8)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            **process_group_kwargs(),
        )
        attach_process_group(process)
        errors: list[BaseException] = []

        def waiter() -> None:
            try:
                wait_process(process, 8)
            except InterruptedError:
                return
            except BaseException as exc:  # noqa: BLE001 - 競合例外を回収する
                errors.append(exc)

        thread = threading.Thread(target=waiter)
        thread.start()
        time.sleep(0.2)
        self.assertTrue(request_cancel(process))
        thread.join(timeout=8)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(process_group_stopped(process))

    def test_comfy_cancelled_job_does_not_post_prompt(self) -> None:
        comfy = ComfyUIImageProvider(
            "http://127.0.0.1:9",
            _ROOT / "generated",
            timeout_seconds=4,
        )
        calls: list[str] = []

        def fake_request(method: str, path: str, **kwargs: object) -> dict:
            calls.append(path)
            if path == "/prompt":
                return {"prompt_id": "should-not-run"}
            return {}

        async def scenario() -> None:
            await comfy.cancel("job-pre")
            with self.assertRaises(ProviderError):
                await comfy.generate({"job_id": "job-pre", "checkpoint": "demo.safetensors"})

        with patch.object(comfy, "_request", side_effect=fake_request):
            asyncio.run(scenario())
        self.assertNotIn("/prompt", calls)

    def test_training_cancel_then_image_job_starts(self) -> None:
        config = load_config(_ROOT)
        ensure_storage_dirs(config)
        db = Database(config.storage.runtime / f"third_cancel_{uuid4().hex}.sqlite3")
        gpu = GpuResourceManager(allow_unknown=True)
        generation = GenerationManager(
            config,
            db,
            gpu,
            CharacterService(db, config),
            LoraService(db, config),
        )
        from modelforge.training.dataset import DatasetBuilder
        from modelforge.training.manager import TrainingManager

        image = config.storage.datasets / f"train_{uuid4().hex}.png"
        write_solid_png(image, 64, 64)
        dataset = DatasetBuilder(db, config).build([str(image)])
        script = config.storage.runtime / f"trainer_{uuid4().hex}.py"
        script.write_text(
            "import signal, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "time.sleep(30)\n",
            encoding="utf-8",
        )
        manager = TrainingManager(db, config, gpu, LoraService(db, config))
        job = manager.enqueue(dataset["dataset_id"], {})
        error: list[BaseException] = []

        def runner() -> None:
            try:
                manager.run(job["job_id"], dataset["dataset_id"], {}, True)
            except BaseException as exc:  # noqa: BLE001
                error.append(exc)

        with patch.dict(os.environ, {"MODELFORGE_LORA_TRAINER": str(script)}):
            thread = threading.Thread(target=runner)
            thread.start()
            for _ in range(50):
                if manager._process is not None:
                    break
                time.sleep(0.1)
            self.assertIsNotNone(manager._process)
            started = time.time()
            cancelled = manager.cancel(job["job_id"])
            thread.join(timeout=8)
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertFalse(thread.is_alive())
        self.assertLess(time.time() - started, 8)
        self.assertTrue(error)
        self.assertIsNone(gpu.active_role)
        result = asyncio.run(
            generation.generate_now({"provider_id": "fake", "positive_prompt": "after-cancel"})
        )
        self.assertEqual(result["status"], "completed")


class ThirdPrefsTests(unittest.TestCase):
    """陳腐化した ui_prefs で後続操作が止まらないこと。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(create_app())

    def test_stale_checkpoint_does_not_block_vae_put_or_generate(self) -> None:
        config = load_config(_ROOT)
        ensure_storage_dirs(config)
        previous = load_ui_prefs(config)
        missing = config.storage.models / f"gone_{uuid4().hex}.safetensors"
        vae = config.storage.models / f"vae_{uuid4().hex}.safetensors"
        vae.write_bytes(b"vae")
        prefs_path(config).write_text(
            json.dumps(
                {
                    "checkpoint_path": str(missing),
                    "vae_path": "",
                    "llm_model_path": "",
                }
            ),
            encoding="utf-8",
        )
        try:
            loaded = self.client.get("/api/ui/prefs")
            self.assertEqual(loaded.status_code, 200)
            self.assertEqual(loaded.json()["checkpoint_path"], "")
            saved = self.client.put("/api/ui/prefs", json={"vae_path": str(vae)})
            self.assertEqual(saved.status_code, 200)
            self.assertEqual(saved.json()["vae_path"], str(vae.resolve()))
            generated = self.client.post(
                "/api/image/generate",
                json={"provider_id": "fake", "positive_prompt": "no-checkpoint"},
            )
            self.assertEqual(generated.status_code, 200)
        finally:
            if vae.exists():
                vae.unlink()
            save_ui_prefs(config, previous)

    def test_llm_name_requires_gguf_and_length_limit(self) -> None:
        config = load_config(_ROOT)
        ensure_storage_dirs(config)
        previous = load_ui_prefs(config)
        try:
            with self.assertRaises(StorageError):
                save_ui_prefs(config, {"llm_model_path": "qwen-without-suffix"})
            with self.assertRaises(StorageError):
                save_ui_prefs(config, {"checkpoint_path": "x" * 600})
            saved = save_ui_prefs(config, {"llm_model_path": "local-qwen.gguf"})
            self.assertEqual(saved["llm_model_path"], "local-qwen.gguf")
        finally:
            save_ui_prefs(config, previous)

    def test_ui_shows_prefs_save_error(self) -> None:
        html = (_ROOT / "modelforge" / "web" / "index.html").read_text(encoding="utf-8")
        script = (_ROOT / "modelforge" / "web" / "app.js").read_text(encoding="utf-8")
        self.assertIn("prefsStatus", html)
        self.assertIn("モデルパスを保存できません", script)
        self.assertIn("await saveModelPrefs();", script)


class ThirdFollowupDocsTests(unittest.TestCase):
    """#10 の .blend fail-closed 明示。"""

    def test_blend_fail_closed_is_documented(self) -> None:
        html = (_ROOT / "modelforge" / "web" / "index.html").read_text(encoding="utf-8")
        guide = (_ROOT / "docs" / "UI_GUIDE.md").read_text(encoding="utf-8")
        self.assertIn(".blend", html)
        self.assertIn(".blend", guide)


if __name__ == "__main__":
    unittest.main()
