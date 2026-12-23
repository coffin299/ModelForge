"""再テスト第4回の残件。実モデル・実GPU・実Blenderは使わない。"""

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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from modelforge.character.service import CharacterService
from modelforge.config import load_config
from modelforge.db.store import Database
from modelforge.errors import GpuError, ProviderError, StorageError
from modelforge.gpu.manager import GpuResourceManager, GpuSnapshot
from modelforge.gpu.residency import ModelResidencyController
from modelforge.image.generation import GenerationManager
from modelforge.image.pngutil import write_solid_png
from modelforge.image.providers.comfyui import ComfyUIImageProvider
from modelforge.image.providers.diffusers_provider import DiffusersWorkerProvider
from modelforge.image.providers.mock import MockImageProvider
from modelforge.lora.service import LoraService
from modelforge.procutil import (
    _pid_alive,
    attach_process_group,
    process_group_kwargs,
    process_group_stopped,
    request_cancel,
)
from modelforge.storage import ensure_storage_dirs
from modelforge.threed.generation import ThreeDGenerationManager
from modelforge.threed.providers.hunyuan import Hunyuan3DProvider
from modelforge.threed.providers.worker import _ACTIVE_WORKERS, run_worker_job, wait_for_workers
from modelforge.ui_prefs import load_ui_prefs, prefs_path, save_ui_prefs

_ROOT = Path(__file__).resolve().parents[1]


def _gpu_snapshot(used_mb: int = 4000) -> GpuSnapshot:
    """実測できる GPU がある前提のスタブ。"""
    return GpuSnapshot(True, "gpu", 8000, used_mb, 8000 - used_mb, "nvidia-smi")


class _ForgeFailHandler(BaseHTTPRequestHandler):
    """到達可能だが txt2img が失敗し、実ロードもしない Forge スタブ。"""

    reload_ok = False

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/sdapi/v1/sd-models"):
            self._send(200, b"[]")
            return
        self._send(404, b"{}")

    def do_POST(self) -> None:  # noqa: N802
        if self.path.startswith("/sdapi/v1/reload-checkpoint"):
            self._send(200 if self.reload_ok else 404, b"{}")
            return
        if self.path.startswith("/sdapi/v1/txt2img"):
            self._send(500, b'{"error":"load failed"}')
            return
        if self.path.startswith("/sdapi/v1/unload-checkpoint"):
            self._send(200, b"{}")
            return
        self._send(404, b"{}")

    def _send(self, code: int, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _ForgeLoadedFailHandler(_ForgeFailHandler):
    """reload は成功するが txt2img が失敗する Forge スタブ。"""

    reload_ok = True


class FourthForgeHaltTests(unittest.TestCase):
    """Forge 生成失敗で halt しないこと。"""

    def setUp(self) -> None:
        self.config = load_config(_ROOT)
        ensure_storage_dirs(self.config)
        self.db = Database(self.config.storage.runtime / f"fourth7_{uuid4().hex}.sqlite3")
        self.gpu = GpuResourceManager(allow_unknown=True)
        self.characters = CharacterService(self.db, self.config)
        self.loras = LoraService(self.db, self.config)

    def _serve(self, handler: type[BaseHTTPRequestHandler]) -> ThreadingHTTPServer:
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server

    def test_forge_generate_failure_does_not_halt(self) -> None:
        server = self._serve(_ForgeFailHandler)
        generation = GenerationManager(
            self.config,
            self.db,
            self.gpu,
            self.characters,
            self.loras,
        )
        self.gpu.snapshot = lambda: _gpu_snapshot()  # type: ignore[method-assign]
        try:
            with patch.dict(
                os.environ,
                {"MODELFORGE_FORGE_URL": f"http://127.0.0.1:{server.server_address[1]}"},
            ):
                with self.assertRaises(ProviderError):
                    asyncio.run(
                        generation.generate_now(
                            {"provider_id": "forge", "positive_prompt": "fail-load"}
                        )
                    )
            self.assertFalse(generation.residency.status()["halted"])
            result = asyncio.run(
                generation.generate_now(
                    {"provider_id": "mock", "positive_prompt": "after-forge-fail"}
                )
            )
            self.assertEqual(result["status"], "completed")
        finally:
            server.shutdown()
            server.server_close()

    def test_loaded_forge_unchanged_vram_still_halts(self) -> None:
        server = self._serve(_ForgeLoadedFailHandler)
        generation = GenerationManager(
            self.config,
            self.db,
            self.gpu,
            self.characters,
            self.loras,
        )
        self.gpu.snapshot = lambda: _gpu_snapshot()  # type: ignore[method-assign]
        try:
            with patch.dict(
                os.environ,
                {"MODELFORGE_FORGE_URL": f"http://127.0.0.1:{server.server_address[1]}"},
            ):
                with self.assertRaises((ProviderError, GpuError)):
                    asyncio.run(
                        generation.generate_now(
                            {"provider_id": "forge", "positive_prompt": "loaded-fail"}
                        )
                    )
            self.assertTrue(generation.residency.status()["halted"])
        finally:
            server.shutdown()
            server.server_close()


class FourthCancelTests(unittest.TestCase):
    """3D status 中キャンセルと Worker 死亡待ち。"""

    def _status_script(self) -> Path:
        config = load_config(_ROOT)
        ensure_storage_dirs(config)
        script = config.storage.runtime / f"hy_worker_{uuid4().hex}.py"
        script.write_text(
            "import json, sys, time\n"
            "from pathlib import Path\n"
            f"marker = Path(r'{script}')\n"
            "command = sys.argv[1] if len(sys.argv) > 1 else 'status'\n"
            "if command == 'status':\n"
            "    Path(str(marker) + '.status').write_text('1', encoding='utf-8')\n"
            "    time.sleep(3)\n"
            "    print('available')\n"
            "    raise SystemExit(0)\n"
            "Path(str(marker) + '.generate').write_text('1', encoding='utf-8')\n"
            "time.sleep(8)\n"
            "print(json.dumps({'status': 'completed'}))\n",
            encoding="utf-8",
        )
        return script

    def test_hunyuan_status_does_not_block_cancel(self) -> None:
        script = self._status_script()
        provider = Hunyuan3DProvider(_ROOT / "generated" / "threed", _ROOT / "models")
        provider._worker_script = lambda: script  # type: ignore[method-assign]
        job_id = f"hy_{uuid4().hex}"

        async def scenario() -> dict:
            task = asyncio.create_task(
                provider.generate(
                    {
                        "job_id": job_id,
                        "views": {"front": "front.png"},
                        "timeout_seconds": 8,
                    }
                )
            )
            marker = Path(str(script) + ".status")
            for _ in range(80):
                if marker.is_file():
                    break
                await asyncio.sleep(0.05)
            began = time.time()
            cancelled = await provider.cancel(job_id)
            elapsed = time.time() - began
            with self.assertRaises(ProviderError):
                await task
            return {"cancelled": cancelled, "elapsed": elapsed}

        with patch.dict(os.environ, {"MODELFORGE_HUNYUAN3D_PYTHON": sys.executable}):
            result = asyncio.run(scenario())
        generate_marker = Path(str(script) + ".generate")
        self.assertLess(result["elapsed"], 2.5)
        self.assertFalse(generate_marker.exists())
        if not result["cancelled"].get("stopped"):
            self.assertNotEqual(result["cancelled"].get("status"), "cancelled")

    def test_threed_manager_cancel_during_status_releases_gpu(self) -> None:
        config = load_config(_ROOT)
        ensure_storage_dirs(config)
        db = Database(config.storage.runtime / f"fourth3d_{uuid4().hex}.sqlite3")
        gpu = GpuResourceManager(allow_unknown=True)
        manager = ThreeDGenerationManager(
            config,
            db,
            gpu,
            CharacterService(db, config),
        )
        script = self._status_script()
        front = config.storage.generated / f"front_{uuid4().hex}.png"
        left = config.storage.generated / f"left_{uuid4().hex}.png"
        right = config.storage.generated / f"right_{uuid4().hex}.png"
        back = config.storage.generated / f"back_{uuid4().hex}.png"
        write_solid_png(front, 64, 64, (0x10, 0x20, 0x30))
        write_solid_png(left, 64, 64, (0x40, 0x50, 0x60))
        write_solid_png(right, 64, 64, (0xA0, 0xB0, 0xC0))
        write_solid_png(back, 64, 64, (0x70, 0x80, 0x90))

        async def scenario() -> dict:
            job = manager.create_job(
                {
                    "provider_id": "hunyuan3d-2mv",
                    "views": {
                        "front": str(front),
                        "left": str(left),
                        "right": str(right),
                        "back": str(back),
                    },
                }
            )
            task = asyncio.create_task(manager.run_job(job["job_id"]))
            marker = Path(str(script) + ".status")
            for _ in range(80):
                if marker.is_file():
                    break
                await asyncio.sleep(0.05)
            cancelled = await manager.cancel_active(job["job_id"])
            with self.assertRaises(Exception):
                await task
            return cancelled

        def fake_script(provider: Hunyuan3DProvider) -> Path:
            return script

        with patch.dict(os.environ, {"MODELFORGE_HUNYUAN3D_PYTHON": sys.executable}):
            with patch.object(Hunyuan3DProvider, "_worker_script", fake_script):
                cancelled = asyncio.run(scenario())
        self.assertIsNone(gpu.active_role)
        self.assertFalse(Path(str(script) + ".generate").exists())
        if not cancelled.get("stopped", True):
            self.assertNotEqual(cancelled.get("status"), "cancelled")

    def test_image_cancel_waits_for_worker_before_next_load(self) -> None:
        config = load_config(_ROOT)
        ensure_storage_dirs(config)
        db = Database(config.storage.runtime / f"fourthimg_{uuid4().hex}.sqlite3")
        gpu = GpuResourceManager(allow_unknown=True)
        generation = GenerationManager(
            config,
            db,
            gpu,
            CharacterService(db, config),
            LoraService(db, config),
        )
        script = config.storage.runtime / f"img_worker_{uuid4().hex}.py"
        script.write_text(
            "import signal, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "time.sleep(30)\n",
            encoding="utf-8",
        )
        worker_pid = {"value": 0}
        loaded_while_alive = {"value": False}
        original_prepare = generation.residency.prepare

        async def watching_prepare(*args: object, **kwargs: object):
            pid = int(worker_pid["value"])
            if pid and _pid_alive(pid):
                loaded_while_alive["value"] = True
            return await original_prepare(*args, **kwargs)

        async def fake_status(provider: DiffusersWorkerProvider) -> dict:
            return {"provider_id": "diffusers", "available": True}

        async def fake_capabilities(provider: DiffusersWorkerProvider) -> dict:
            return {
                "txt2img": True,
                "img2img": False,
                "lora": True,
                "cancel": True,
                "reference_images": False,
            }

        async def fake_load(
            provider: DiffusersWorkerProvider,
            config: dict | None = None,
        ) -> dict:
            return {"loaded": True}

        async def fake_generate(
            provider: DiffusersWorkerProvider,
            request: dict,
        ) -> dict:
            await asyncio.to_thread(
                run_worker_job,
                str(request.get("job_id")),
                sys.executable,
                [str(script)],
                None,
                20,
            )
            return {"status": "completed", "image_path": None}

        async def scenario() -> None:
            job_id = f"job_{uuid4().hex}"
            first = asyncio.create_task(
                generation.generate_now(
                    {
                        "job_id": job_id,
                        "provider_id": "diffusers",
                        "positive_prompt": "worker-lock",
                    }
                )
            )
            for _ in range(80):
                process = _ACTIVE_WORKERS.get(job_id)
                if process is not None:
                    worker_pid["value"] = int(process.pid)
                    break
                await asyncio.sleep(0.05)
            self.assertGreater(worker_pid["value"], 0)
            await generation.cancel_active(job_id)
            second = asyncio.create_task(
                generation.generate_now(
                    {"provider_id": "mock", "positive_prompt": "after-worker"}
                )
            )
            with self.assertRaises(ProviderError):
                await first
            result = await second
            self.assertEqual(result["status"], "completed")

        generation.residency.prepare = watching_prepare  # type: ignore[method-assign]
        with patch.object(DiffusersWorkerProvider, "get_status", fake_status):
            with patch.object(DiffusersWorkerProvider, "load_model", fake_load):
                with patch.object(DiffusersWorkerProvider, "generate", fake_generate):
                    with patch.object(
                        DiffusersWorkerProvider,
                        "get_capabilities",
                        fake_capabilities,
                    ):
                        asyncio.run(scenario())
        self.assertFalse(loaded_while_alive["value"])
        self.assertFalse(_pid_alive(int(worker_pid["value"])))
        self.assertTrue(wait_for_workers())
        _ = MockImageProvider


class FourthFollowupTests(unittest.TestCase):
    """優先4の回帰。"""

    def test_setsid_child_is_not_reported_stopped(self) -> None:
        marker = _ROOT / "runtime" / f"setsid_{uuid4().hex}.pid"
        marker.parent.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            child_code = (
                "import signal, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "time.sleep(20)\n"
            )
        else:
            child_code = (
                "import os, signal, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "os.setsid()\n"
                "time.sleep(20)\n"
            )
        parent_code = (
            "import subprocess, sys, time\n"
            f"child = subprocess.Popen([sys.executable, '-c', {child_code!r}], "
            "start_new_session=True)\n"
            f"open(r'{marker}', 'w', encoding='utf-8').write(str(child.pid))\n"
            "time.sleep(20)\n"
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
            # 親が生きている間に子孫 PID を記録する。
            self.assertFalse(process_group_stopped(process))
            process.terminate()
            process.wait(timeout=5)
            self.assertTrue(_pid_alive(child_pid))
            self.assertFalse(process_group_stopped(process))
            stopped = request_cancel(process)
            if _pid_alive(child_pid):
                self.assertFalse(stopped)
        finally:
            request_cancel(process)
            if child_pid and _pid_alive(child_pid):
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(child_pid), "/F"],
                        capture_output=True,
                        check=False,
                    )
                else:
                    os.kill(child_pid, signal.SIGKILL)
            if process.stdout:
                process.stdout.close()
            if process.stderr:
                process.stderr.close()
            if marker.exists():
                marker.unlink()

    def test_delayed_old_finish_does_not_steal_next_lock(self) -> None:
        gpu = GpuResourceManager(allow_unknown=True)
        residency = ModelResidencyController(gpu, eject_after_use=True, settle_ms=0)
        asyncio.run(residency.prepare("image"))
        old_token = residency._owner_token
        asyncio.run(residency.finish("image", owner_token=old_token))
        asyncio.run(residency.prepare("llm"))
        with self.assertRaises(GpuError):
            asyncio.run(residency.finish("image", owner_token=old_token))
        with self.assertRaises(GpuError):
            asyncio.run(residency.finish("image"))
        self.assertTrue(residency._lock.locked())
        asyncio.run(residency.finish("llm", owner_token=residency._owner_token))

    def test_comfy_cancel_during_prompt_reinterrupts(self) -> None:
        comfy = ComfyUIImageProvider(
            "http://127.0.0.1:9",
            _ROOT / "generated",
            timeout_seconds=4,
        )
        calls: list[str] = []

        def fake_request(method: str, path: str, **kwargs: object) -> dict:
            calls.append(path)
            if path == "/prompt":
                comfy._cancelled.add("job-mid")
                return {"prompt_id": "prompt-mid"}
            return {}

        async def scenario() -> None:
            with self.assertRaises(ProviderError):
                await comfy.generate(
                    {
                        "job_id": "job-mid",
                        "checkpoint": "demo.safetensors",
                    }
                )

        with patch.object(comfy, "_request", side_effect=fake_request):
            asyncio.run(scenario())
        self.assertIn("/prompt", calls)
        prompt_at = calls.index("/prompt")
        self.assertIn("/interrupt", calls[prompt_at + 1 :])

    def test_image_name_requires_suffix_and_get_drops_invalid(self) -> None:
        config = load_config(_ROOT)
        ensure_storage_dirs(config)
        previous = load_ui_prefs(config)
        try:
            with self.assertRaises(StorageError):
                save_ui_prefs(config, {"checkpoint_path": "no-suffix-name"})
            prefs_path(config).write_text(
                json.dumps(
                    {
                        "checkpoint_path": "broken-name",
                        "vae_path": "",
                        "llm_model_path": "also-broken",
                    }
                ),
                encoding="utf-8",
            )
            loaded = load_ui_prefs(config)
            self.assertEqual(loaded["checkpoint_path"], "")
            self.assertEqual(loaded["llm_model_path"], "")
        finally:
            save_ui_prefs(config, previous)


if __name__ == "__main__":
    unittest.main()
