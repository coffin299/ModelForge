"""Diffusers 独立 Worker への接続。本体環境へ推論ライブラリを入れない。"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from modelforge.config import load_config
from modelforge.engines.llama_runtime import diffusers_python
from modelforge.errors import ProviderError
from modelforge.image.providers.base import ImageGenerationProvider
from modelforge.threed.providers.worker import cancel_worker, run_worker_job


class DiffusersWorkerProvider(ImageGenerationProvider):
    """別プロセスの Worker を起動する。torch が無ければ失敗を返す。"""

    provider_type = "diffusers"

    def __init__(self, output_dir: Path, provider_id: str = "diffusers") -> None:
        self.provider_id = provider_id
        self.output_dir = output_dir
        # 実行中ジョブ。キャンセル時に Worker を止める。
        self._active_job_id: str | None = None

    def _python(self) -> str:
        """独立 Worker Python を返す。本体 Python へは倒さない。"""
        config = load_config()
        python = diffusers_python(config)
        if python is None:
            raise ProviderError(
                "Diffusers Worker 用 Python がありません。"
                " 設定画面からローカル推論エンジンを導入してください。"
            )
        return str(python)

    def _worker_env(self) -> dict[str, str]:
        """Worker から本体パッケージを読めるようにする。"""
        config = load_config()
        current = os.environ.get("PYTHONPATH", "")
        root = str(config.root)
        joined = root if not current else root + os.pathsep + current
        return {"PYTHONPATH": joined}

    async def get_status(self) -> dict[str, Any]:
        try:
            completed = await asyncio.to_thread(
                run_worker_job,
                f"status-{self.provider_id}",
                self._python(),
                ["-m", "modelforge.workers.diffusers_worker", "status"],
                None,
                15,
                self._worker_env(),
            )
        except (OSError, TimeoutError, ProviderError) as exc:
            return {
                "provider_id": self.provider_id,
                "available": False,
                "detail": str(exc),
            }
        available = completed.returncode == 0
        return {
            "provider_id": self.provider_id,
            "available": available,
            "detail": (completed.stdout or completed.stderr).strip(),
        }

    async def get_capabilities(self) -> dict[str, Any]:
        status = await self.get_status()
        available = bool(status.get("available"))
        return {
            "txt2img": available,
            "img2img": False,
            "lora": available,
            "vae": available,
            "cancel": True,
            "reference_images": False,
        }

    async def list_models(self) -> list[dict[str, Any]]:
        return []

    async def generate(self, request: dict[str, Any]) -> dict[str, Any]:
        job_id = str(request.get("job_id"))
        output_path = self.output_dir / job_id / "result.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(request)
        payload["output_path"] = str(output_path)
        self._active_job_id = job_id
        try:
            completed = await asyncio.to_thread(
                run_worker_job,
                job_id,
                self._python(),
                ["-m", "modelforge.workers.diffusers_worker", "generate"],
                payload,
                int(request.get("timeout_seconds", 900)),
                self._worker_env(),
            )
        except (TimeoutError, ProviderError) as exc:
            raise ProviderError(str(exc)) from exc
        finally:
            self._active_job_id = None
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            raise ProviderError(
                "Diffusers Worker が利用できません。"
                + (f" {detail}" if detail else "")
            )
        return json.loads(completed.stdout)

    async def get_job_status(self, job_id: str) -> dict[str, Any]:
        return {"job_id": job_id, "status": "unknown"}

    async def cancel(self, job_id: str) -> dict[str, Any]:
        # 実行中 Worker があればプロセスグループごと止める。
        stopped = await asyncio.to_thread(cancel_worker, job_id)
        # 止まっていないのに cancelled と申告しない。
        status = "cancelled" if stopped else "cancelling"
        return {"job_id": job_id, "status": status, "stopped": stopped}

    async def load_model(self, config: dict[str, Any] | None = None) -> dict[str, Any]:
        """Diffusers は generate 時に Worker プロセス内でロードする。"""
        status = await self.get_status()
        return {
            "provider_id": self.provider_id,
            "loaded": bool(status.get("available")),
            "detail": config or {},
        }

    async def unload_model(self) -> dict[str, Any]:
        """Worker プロセス終了で VRAM が解放される。"""
        # 常駐サーバではないため、追加の unload API は不要。
        return {
            "provider_id": self.provider_id,
            "loaded": False,
            "ejected": True,
            "unload_kind": "worker",
        }
