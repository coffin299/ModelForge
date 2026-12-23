"""3D モデルの Checkpoint 誤指定と、llama-server のコンテキスト長の回帰テスト。"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import requests

from modelforge.config import load_config
from modelforge.engines import llama_runtime
from modelforge.errors import ProviderError
from modelforge.image.providers import diffusers_provider
from modelforge.image.scan import lacks_diffusion_weights, scan_models
from modelforge.prompt.providers.llamacpp import LlamaCppPromptProvider
from modelforge.workers.diffusers_worker import _load_pipeline


def _write_safetensors(path: Path, key: str) -> Path:
    """テンソル名を 1 つ持つ、ヘッダだけの safetensors を作る。"""
    header = json.dumps({key: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}})
    payload = header.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(payload).to_bytes(8, "little") + payload + b"\0" * 4)
    return path


class _TempCase(unittest.TestCase):
    """一時フォルダを用意する。"""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)


class CheckpointDetectionTests(_TempCase):
    """3D モデルを画像 Checkpoint として扱わない。"""

    def test_scan_separates_non_diffusion_files(self) -> None:
        _write_safetensors(self.root / "sd" / "sd.safetensors", "model.diffusion_model.a")
        _write_safetensors(self.root / "3d" / "model.safetensors", "backbone.main_blocks.0")
        found = {item["name"]: item["model_type"] for item in scan_models([self.root])}
        self.assertEqual(found, {"sd": "checkpoint", "model": "other"})

    def test_unreadable_header_is_not_rejected(self) -> None:
        broken = self.root / "broken.safetensors"
        broken.write_bytes(b"not a safetensors file")
        self.assertFalse(lacks_diffusion_weights(broken))
        self.assertFalse(lacks_diffusion_weights(self.root / "legacy.ckpt"))

    def test_generate_rejects_3d_model_before_worker(self) -> None:
        model = _write_safetensors(self.root / "model.safetensors", "image_tokenizer.a")
        provider = diffusers_provider.DiffusersWorkerProvider(self.root / "out")
        with patch.object(diffusers_provider, "run_worker_job") as worker:
            with self.assertRaisesRegex(ProviderError, "Checkpoint ではありません"):
                asyncio.run(provider.generate({"job_id": "j", "checkpoint": str(model)}))
        worker.assert_not_called()


class PipelineSelectionTests(unittest.TestCase):
    """SDXL 用クラスで読めてしまう SD1.5 を見分ける。"""

    def _load(self, encoder: object | None) -> str:
        """第 2 エンコーダの有無を指定して、選ばれた側を返す。"""
        sdxl = SimpleNamespace(
            from_single_file=lambda *_a, **_k: SimpleNamespace(
                text_encoder_2=encoder, kind="sdxl"
            )
        )
        sd = SimpleNamespace(
            from_single_file=lambda *_a, **_k: SimpleNamespace(kind="sd")
        )
        return _load_pipeline(Path("model.safetensors"), None, sdxl, sd).kind

    def test_sd15_uses_sd_pipeline(self) -> None:
        self.assertEqual(self._load(None), "sd")

    def test_sdxl_keeps_sdxl_pipeline(self) -> None:
        self.assertEqual(self._load(object()), "sdxl")


class LlamaContextTests(_TempCase):
    """llama-server の起動引数と、失敗理由の表示。"""

    def _command(self, context_size: int) -> list[str]:
        """起動せずに、組み立てた起動引数だけを受け取る。"""
        base = load_config()
        config = dataclasses.replace(
            base,
            storage=dataclasses.replace(base.storage, runtime=self.root),
            image=dataclasses.replace(base.image, llm_context_size=context_size),
        )
        gguf = self.root / "model.gguf"
        gguf.write_bytes(b"GGUF")
        runtime = llama_runtime.LlamaRuntime()
        captured: list[str] = []

        def fake_popen(command: list[str], **_kwargs: object) -> None:
            captured.extend(command)
            raise OSError("テストでは起動しない")

        with patch.object(runtime, "server_reachable", return_value=False), \
                patch.object(runtime, "discover_executable",
                             return_value=Path("llama-server")), \
                patch.object(llama_runtime, "_gpu_available", return_value=False), \
                patch.object(llama_runtime.subprocess, "Popen", fake_popen):
            with self.assertRaises(ProviderError):
                runtime.ensure_started(config, str(gguf), "http://127.0.0.1:8080/v1")
        return captured

    def test_context_and_parallel_are_limited(self) -> None:
        command = self._command(16384)
        self.assertEqual(command[command.index("-c") + 1], "16384")
        self.assertEqual(command[command.index("-np") + 1], "1")

    def test_zero_context_uses_model_default(self) -> None:
        self.assertNotIn("-c", self._command(0))

    def test_default_config_limits_context(self) -> None:
        image = load_config().image
        self.assertEqual(image.llm_context_size, 16384)
        self.assertEqual(image.llm_timeout_seconds, 300)

    def test_timeout_is_reported(self) -> None:
        provider = LlamaCppPromptProvider("http://127.0.0.1:8080/v1", "m", 7)
        with patch.object(requests, "post", side_effect=requests.ReadTimeout()):
            with self.assertRaisesRegex(ProviderError, "7 秒以内"):
                asyncio.run(provider.enhance({"system_prompt": "s", "user_prompt": "u"}))


if __name__ == "__main__":
    unittest.main()
