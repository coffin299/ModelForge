"""再テスト第5回の残件。実モデル・実GPU・実Blenderは使わない。"""

from __future__ import annotations

import asyncio
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from modelforge.api.app import create_app
from modelforge.character.service import CharacterService
from modelforge.config import load_config
from modelforge.db.store import Database
from modelforge.errors import GpuError, JobError, ProviderError, TrainingError
from modelforge.gpu.manager import GpuResourceManager, GpuSnapshot
from modelforge.gpu.residency import ModelResidencyController
from modelforge.image.generation import GenerationManager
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
from modelforge.training.dataset import DatasetBuilder
from modelforge.training.manager import TrainingManager
from tests.fakes import FakeImageProvider
from tests.samples import write_solid_png, write_trainer_script

_ROOT = Path(__file__).resolve().parents[1]


def _gpu_snapshot(used_mb: int = 4000) -> GpuSnapshot:
    """実測できる GPU がある前提のスタブ。"""
    return GpuSnapshot(True, "gpu", 8000, used_mb, 8000 - used_mb, "nvidia-smi")


class _ForgeOomAfterLoadHandler(BaseHTTPRequestHandler):
    """reload は失敗するが、txt2img 中に VRAM が増えて OOM する Forge スタブ。"""

    loaded = False

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/sdapi/v1/sd-models"):
            self._send(200, b"[]")
            return
        if self.path.startswith("/sdapi/v1/memory"):
            used = 3_500_000_000 if self.loaded else 200_000_000
            body = (
                '{"cuda":{"system":{"used":%d}}}' % used
            ).encode("utf-8")
            self._send(200, body)
            return
        if self.path.startswith("/sdapi/v1/progress"):
            self._send(200, b'{"progress":0,"state":{}}')
            return
        self._send(404, b"{}")

    def do_POST(self) -> None:  # noqa: N802
        if self.path.startswith("/sdapi/v1/reload-checkpoint"):
            self._send(404, b"{}")
            return
        if self.path.startswith("/sdapi/v1/txt2img"):
            type(self).loaded = True
            self._send(500, b'{"error":"CUDA out of memory"}')
            return
        if self.path.startswith("/sdapi/v1/unload-checkpoint"):
            type(self).loaded = False
            self._send(200, b"{}")
            return
        self._send(404, b"{}")

    def _send(self, code: int, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class FifthCancelTests(unittest.TestCase):
    """二重キャンセルと完了済みジョブの状態保持。"""

    def setUp(self) -> None:
        self.config = load_config(_ROOT)
        ensure_storage_dirs(self.config)
        self.db = Database(self.config.storage.runtime / f"fifth7_{uuid4().hex}.sqlite3")
        self.gpu = GpuResourceManager(allow_unknown=True)
        self.characters = CharacterService(self.db, self.config)
        self.loras = LoraService(self.db, self.config)
        self.generation = GenerationManager(
            self.config,
            self.db,
            self.gpu,
            self.characters,
            self.loras,
        )

    def test_double_cancel_releases_gpu_lock(self) -> None:
        started = threading.Event()
        original = FakeImageProvider.generate

        async def slow_generate(provider: FakeImageProvider, request: dict) -> dict:
            started.set()
            for _ in range(80):
                if provider._jobs.get(str(request.get("job_id")), {}).get("status") == "cancelled":
                    raise ProviderError("画像生成はキャンセルされました。")
                await asyncio.sleep(0.05)
            return await original(provider, request)

        original_wait = __import__(
            "modelforge.image.generation",
            fromlist=["wait_for_workers"],
        ).wait_for_workers

        def slow_wait() -> bool:
            # finally 内の待機を長くし、2 回目キャンセルが当たるようにする。
            time.sleep(0.35)
            return original_wait()

        for delay in (0.0, 0.05, 0.3, 0.6):
            started.clear()
            job_id = f"job_{uuid4().hex}"

            async def scenario() -> None:
                task = asyncio.create_task(
                    self.generation.generate_now(
                        {
                            "job_id": job_id,
                            "provider_id": "fake",
                            "positive_prompt": "double-cancel",
                        }
                    )
                )
                await asyncio.to_thread(started.wait, 5)
                await self.generation.cancel_active(job_id)
                await asyncio.sleep(delay)
                await self.generation.cancel_active(job_id)
                with self.assertRaises(ProviderError):
                    await task

            with patch.object(FakeImageProvider, "generate", slow_generate):
                with patch(
                    "modelforge.image.generation.wait_for_workers",
                    side_effect=slow_wait,
                ):
                    asyncio.run(scenario())
            self.assertIsNone(self.gpu.active_role)
            self.assertFalse(self.generation.residency._lock.locked())
            follow = asyncio.run(
                self.generation.generate_now(
                    {"provider_id": "fake", "positive_prompt": f"after-{delay}"}
                )
            )
            self.assertEqual(follow["status"], "completed")

    def test_completed_and_missing_cancel_do_not_overwrite(self) -> None:
        result = asyncio.run(
            self.generation.generate_now(
                {"provider_id": "fake", "positive_prompt": "done"}
            )
        )
        job_id = result["job_id"]
        cancelled = asyncio.run(self.generation.cancel_active(job_id))
        self.assertEqual(cancelled["status"], "completed")
        self.assertEqual(self.db.get_job(job_id)["status"], "completed")
        with self.assertRaises(JobError):
            asyncio.run(self.generation.cancel_active("missing-job"))
        client = TestClient(create_app())
        missing = client.post("/api/image/jobs/missing-job/cancel")
        self.assertEqual(missing.status_code, 404)

    def test_completed_threed_and_training_cancel_keep_status(self) -> None:
        views = {}
        for name, color in {
            "front": (0x10, 0x20, 0x30),
            "left": (0x40, 0x50, 0x60),
            "right": (0xA0, 0xB0, 0xC0),
            "back": (0x70, 0x80, 0x90),
        }.items():
            path = self.config.storage.generated / f"{name}_{uuid4().hex}.png"
            write_solid_png(path, 64, 64, color)
            views[name] = str(path)
        threed = ThreeDGenerationManager(
            self.config,
            self.db,
            self.gpu,
            self.characters,
        )
        job = asyncio.run(
            threed.generate_now({"provider_id": "fake", "views": views})
        )
        cancelled = asyncio.run(threed.cancel_active(job["job_id"]))
        self.assertEqual(cancelled["status"], "completed")
        image_path = self.config.storage.datasets / f"fifth_{uuid4().hex}.png"
        write_solid_png(image_path, 64, 64)
        dataset = DatasetBuilder(self.db, self.config).build([str(image_path)])
        manager = TrainingManager(self.db, self.config, self.gpu, self.loras)
        trainer = write_trainer_script(_ROOT / "runtime" / "fake_trainer.py")
        with patch.dict(os.environ, {"MODELFORGE_LORA_TRAINER": str(trainer)}):
            trained = manager.start(dataset["dataset_id"], {})
        kept = manager.cancel(trained["job_id"])
        self.assertEqual(kept["status"], "completed")
        with self.assertRaises(TrainingError):
            manager.cancel("missing-train")


class FifthFollowupTests(unittest.TestCase):
    """優先3の回帰。"""

    def test_parent_exit_daemon_child_is_not_reported_stopped(self) -> None:
        marker = _ROOT / "runtime" / f"daemon_{uuid4().hex}.pid"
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
            f"child = subprocess.Popen([sys.executable, '-c', {child_code!r}])\n"
            f"open(r'{marker}', 'w', encoding='utf-8').write(str(child.pid))\n"
            "time.sleep(0.3)\n"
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
            process.wait(timeout=5)
            for _ in range(50):
                if marker.is_file() and marker.read_text(encoding="utf-8").strip():
                    child_pid = int(marker.read_text(encoding="utf-8").strip())
                    break
                time.sleep(0.05)
            self.assertGreater(child_pid, 0)
            self.assertTrue(_pid_alive(child_pid))
            # 親が先に死んでも、残存子孫を stopped と申告しない。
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

    def test_staggered_double_finish_does_not_release_next_lock(self) -> None:
        gpu = GpuResourceManager(allow_unknown=True)
        residency = ModelResidencyController(gpu, eject_after_use=True, settle_ms=0)
        started = asyncio.Event()

        class SlowUnload:
            # 実 GPU を使わない代役なので、VRAM の実測確認をしない。
            uses_local_vram = False

            async def unload_model(self) -> dict:
                started.set()
                await asyncio.sleep(0.25)
                return {"provider_id": "fake", "loaded": False, "ejected": True}

        provider = SlowUnload()

        async def scenario() -> None:
            await residency.prepare("image")
            token = residency._owner_token
            residency.remember("image", provider)
            first = asyncio.create_task(
                residency.finish("image", provider, owner_token=token)
            )
            await started.wait()
            second = asyncio.create_task(
                residency.finish("image", provider, owner_token=token)
            )
            await first
            await residency.prepare("llm")
            try:
                await second
            except GpuError:
                # 遅延 finish は拒否されてよい。次ロックは残す。
                pass
            self.assertTrue(residency._lock.locked())
            await residency.finish("llm", owner_token=residency._owner_token)

        asyncio.run(scenario())

    def test_forge_oom_after_load_is_not_treated_as_unloaded(self) -> None:
        config = load_config(_ROOT)
        ensure_storage_dirs(config)
        db = Database(config.storage.runtime / f"fifthforge_{uuid4().hex}.sqlite3")
        gpu = GpuResourceManager(allow_unknown=True)
        generation = GenerationManager(
            config,
            db,
            gpu,
            CharacterService(db, config),
            LoraService(db, config),
        )
        gpu.snapshot = lambda: _gpu_snapshot()  # type: ignore[method-assign]
        _ForgeOomAfterLoadHandler.loaded = False
        server = ThreadingHTTPServer(("127.0.0.1", 0), _ForgeOomAfterLoadHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch.dict(
                os.environ,
                {"MODELFORGE_FORGE_URL": f"http://127.0.0.1:{server.server_address[1]}"},
            ):
                with self.assertRaises((ProviderError, GpuError)):
                    asyncio.run(
                        generation.generate_now(
                            {"provider_id": "forge", "positive_prompt": "oom-after-load"}
                        )
                    )
            self.assertTrue(generation.residency.status()["halted"])
        finally:
            server.shutdown()
            server.server_close()

    def test_manual_eject_recovery_rechecks_vram(self) -> None:
        gpu = GpuResourceManager(allow_unknown=True)
        residency = ModelResidencyController(gpu, eject_after_use=True, settle_ms=0)
        used = {"mb": 4000}

        def fake_snapshot() -> GpuSnapshot:
            return _gpu_snapshot(used["mb"])

        class Loaded:
            async def unload_model(self) -> dict:
                return {"provider_id": "forge", "loaded": False, "ejected": True}

        gpu.snapshot = fake_snapshot  # type: ignore[method-assign]
        provider = Loaded()
        residency.remember("image", provider)
        residency._loaded_used_mb["image"] = 4000
        asyncio.run(residency.prepare("image"))
        with self.assertRaises(GpuError):
            asyncio.run(
                residency.finish("image", provider, owner_token=residency._owner_token)
            )
        self.assertTrue(residency.status()["halted"])
        with self.assertRaises(GpuError):
            asyncio.run(residency.eject_all())
        # 使用量が戻っていなければ回復扱いにしない。
        self.assertTrue(residency.status()["halted"])
        used["mb"] = 1200
        asyncio.run(residency.eject_all())
        self.assertFalse(residency.status()["halted"])


class FifthStartBatTests(unittest.TestCase):
    """start.bat が既存環境を無断変更しないこと。"""

    def test_start_bat_preserves_venv_and_skips_pip_when_ready(self) -> None:
        text = (_ROOT / "start.bat").read_text(encoding="utf-8")
        self.assertIn('cd /d "%~dp0"', text)
        self.assertIn("if errorlevel 1", text)
        self.assertNotIn("rmdir /s /q", text)
        self.assertNotIn("pip install --upgrade pip", text)
        self.assertIn(".venv.backup-", text)
        self.assertIn("Skipping pip", text)
        self.assertIn("pip.__file__", text)
        self.assertIn(r"%VENV_DIR%\Scripts\python.exe", text)
        self.assertIn("-m pip install -r requirements.txt", text)
        # 遅延展開の閉じ忘れは、部分文字列一致だけでは見逃す。
        self.assertNotRegex(text, r"![A-Za-z_][A-Za-z0-9_]*%")
        self.assertIn("EnableDelayedExpansion", text)
        backup_lines = [
            line.strip()
            for line in text.splitlines()
            if "BACKUP_DIR" in line and "if not exist" in line
        ]
        self.assertEqual(len(backup_lines), 1)
        # 閉じが % だと遅延展開されず、退避確認が常に失敗する。
        self.assertEqual(backup_lines[0], 'if not exist "!BACKUP_DIR!" (')
        self.assertTrue(backup_lines[0].endswith('!" ('))
        self.assertFalse(backup_lines[0].endswith('%" ('))
        for raw in text.splitlines():
            stripped = raw.strip()
            if stripped.startswith("rem ") or stripped.startswith("echo "):
                continue
            opened = stripped.count("!")
            # 実行行の ! は対になっていないと変数展開が壊れる。
            if "!" in stripped:
                self.assertEqual(opened % 2, 0, stripped)
            # !VAR% のような閉じ忘れを、変数名単位で拒否する。
            self.assertNotRegex(stripped, r"![A-Za-z_][A-Za-z0-9_]*%")
            for match in re.finditer(r"!([A-Za-z_][A-Za-z0-9_]*)!", stripped):
                token = match.group(1)
                # 開きの次は、同じ変数を ! で閉じる。
                self.assertIn(f"!{token}!", stripped)
        # POSIX では静的検査までとし、cmd 実行は Windows だけで行う。
        if os.name != "nt":
            return
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / ".venv").mkdir()
            script = work / "backup_check.bat"
            script.write_text(
                "\n".join(
                    [
                        "@echo off",
                        "setlocal EnableDelayedExpansion",
                        'set "BACKUP_DIR=.venv.backup-test"',
                        'ren ".venv" "!BACKUP_DIR!"',
                        'if exist ".venv" exit /b 2',
                        'if not exist "!BACKUP_DIR!" exit /b 3',
                        "exit /b 0",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            completed = subprocess.run(
                ["cmd", "/c", str(script)],
                cwd=str(work),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            self.assertTrue((work / ".venv.backup-test").is_dir())
            self.assertFalse((work / ".venv").exists())


if __name__ == "__main__":
    unittest.main()
