"""ローカル推論エンジンの回帰。実モデル・実GPUは使わない。"""

from __future__ import annotations

import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from modelforge.api.app import create_app
from modelforge.config import load_config
from modelforge.engines.llama_runtime import LlamaRuntime, diffusers_python
from modelforge.engines.setup import (
    _assert_isolated_python,
    _extract_tar,
    _extract_zip,
    install_engines,
)
from modelforge.errors import ConfigError, DownloadError, ProviderError
from modelforge.ui_prefs import provider_model_name
from modelforge.workers.diffusers_worker import generate_image

_ROOT = Path(__file__).resolve().parents[1]


class LocalEngineTests(unittest.TestCase):
    """単体推論の検出、同意、失敗時の扱い。"""

    def setUp(self) -> None:
        self.config = load_config(_ROOT)

    def test_install_requires_consent(self) -> None:
        with self.assertRaises(ConfigError):
            install_engines(self.config, consent=False)

    def test_zip_slip_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "bad.zip"
            dest = Path(tmp) / "out"
            with zipfile.ZipFile(archive, "w") as handle:
                handle.writestr("../escape.txt", "nope")
            with self.assertRaises(DownloadError):
                _extract_zip(archive, dest)
            self.assertFalse((Path(tmp) / "escape.txt").exists())

    def test_tar_slip_is_rejected(self) -> None:
        import tarfile

        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "bad.tar.gz"
            dest = Path(tmp) / "out"
            payload = Path(tmp) / "payload.txt"
            payload.write_text("nope", encoding="utf-8")
            with tarfile.open(archive, "w:gz") as handle:
                handle.add(payload, arcname="../escape.txt")
            with self.assertRaises(DownloadError):
                _extract_tar(archive, dest)
            self.assertFalse((Path(tmp) / "escape.txt").exists())

    def test_llama_discover_uses_explicit_executable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "llama-server.exe"
            fake.write_bytes(b"fake")
            runtime = LlamaRuntime()
            with patch.dict(os.environ, {"MODELFORGE_LLAMA_SERVER": str(fake)}):
                found = runtime.discover_executable(self.config)
            self.assertEqual(found, fake)

    def test_llama_start_without_gguf_fails_closed(self) -> None:
        runtime = LlamaRuntime()
        with patch.object(runtime, "server_reachable", return_value=False):
            with self.assertRaises(ProviderError):
                runtime.ensure_started(
                    self.config,
                    str(Path(tempfile.gettempdir()) / "missing-model.gguf"),
                    "http://127.0.0.1:8080/v1",
                )

    def test_diffusers_python_does_not_fall_back_to_main_interpreter(self) -> None:
        with patch.dict(os.environ, {"MODELFORGE_DIFFUSERS_PYTHON": ""}, clear=False):
            found = diffusers_python(self.config)
        if found is not None:
            self.assertIn("diffusers-venv", str(found))
            self.assertTrue(found.is_file())

    def test_generate_image_requires_checkpoint_file(self) -> None:
        with self.assertRaises(RuntimeError):
            generate_image({"checkpoint": "", "output_path": "out.png"})

    def test_main_python_is_rejected_for_diffusers_install(self) -> None:
        import sys

        with self.assertRaises(ConfigError):
            _assert_isolated_python(self.config, Path(sys.executable))

    def test_diffusers_keeps_checkpoint_filesystem_path(self) -> None:
        path = str((_ROOT / "models" / "demo.safetensors").resolve())
        self.assertEqual(provider_model_name(path, "diffusers"), path)
        self.assertEqual(provider_model_name(path, "forge"), "demo.safetensors")

    def test_engine_api_and_ui(self) -> None:
        client = TestClient(create_app())
        status = client.get("/api/engines")
        self.assertEqual(status.status_code, 200)
        self.assertIn("llama_ready", status.json())
        blocked = client.post("/api/engines/install", json={"consent": False})
        self.assertEqual(blocked.status_code, 401)
        index = client.get("/")
        csrf = index.text.split('name="modelforge-env-csrf" content="', 1)[1].split(
            '"',
            1,
        )[0]
        denied = client.post(
            "/api/engines/install",
            json={"consent": False},
            headers={"X-ModelForge-Env-Csrf": csrf},
        )
        self.assertEqual(denied.status_code, 400)
        self.assertIn("ローカル推論エンジン", index.text)
        self.assertIn("ローカル Diffusers", index.text)


if __name__ == "__main__":
    unittest.main()
