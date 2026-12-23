"""Hunyuan3D-2mv を独立 Worker 経由で呼ぶ Adapter。"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from modelforge.errors import ProviderError
from modelforge.threed.providers.base import ThreeDGenerationProvider
from modelforge.threed.providers.worker import (
    cancel_worker,
    require_worker_python,
    run_worker,
    run_worker_job,
)

# 公式パイプラインが受け取る方向キー。Three-quarter と Face は含めない。
HUNYUAN_VIEW_KEYS = ("front", "left", "back", "right")


class Hunyuan3DProvider(ThreeDGenerationProvider):
    """Hunyuan3D-2mv のマルチビュー形状生成。"""

    provider_id = "hunyuan3d-2mv"
    provider_type = "hunyuan3d"

    def __init__(self, output_dir: Path, model_dir: Path) -> None:
        self.output_dir = output_dir
        self.model_dir = model_dir
        self._jobs: dict[str, dict[str, Any]] = {}

    def _worker_script(self) -> Path:
        return Path(__file__).resolve().parents[2] / "workers" / "hunyuan3d_worker.py"

    async def get_status(self) -> dict[str, Any]:
        python_exe = os.environ.get("MODELFORGE_HUNYUAN3D_PYTHON", "").strip()
        if not python_exe:
            return {
                "provider_id": self.provider_id,
                "available": False,
                "detail": "MODELFORGE_HUNYUAN3D_PYTHON が未設定です。",
            }
        try:
            completed = run_worker(
                python_exe,
                [str(self._worker_script()), "status"],
                timeout_seconds=20,
                extra_env={
                    "MODELFORGE_HUNYUAN3D_ROOT": os.environ.get(
                        "MODELFORGE_HUNYUAN3D_ROOT",
                        "",
                    )
                },
            )
        except (OSError, TimeoutError) as exc:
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
            "model_dir": str(self.model_dir),
            "model_present": (self.model_dir / "hunyuan3d-dit-v2-mv").is_dir(),
        }

    async def get_capabilities(self) -> dict[str, Any]:
        return {
            "multiview": True,
            "single_image": False,
            "texture": False,
            "cancel": True,
            "inputs": list(HUNYUAN_VIEW_KEYS),
            "optional_inputs": ["right"],
            "unsupported_inputs": ["three_quarter", "face_closeup"],
            "outputs": ["glb"],
            "notes": [
                "公式入力は front / left / back / right のみです。",
                "テクスチャ生成は Hunyuan3D-Paint が別途必要です。",
            ],
        }

    async def list_models(self) -> list[dict[str, Any]]:
        return [
            {
                "model_id": "hunyuan3d-2mv",
                "name": "Hunyuan3D-2mv",
                "provider": self.provider_id,
            }
        ]

    async def generate(self, request: dict[str, Any]) -> dict[str, Any]:
        status = await self.get_status()
        if not status.get("available"):
            raise ProviderError(str(status.get("detail") or "Hunyuan3D を利用できません。"))
        python_exe = require_worker_python(
            "MODELFORGE_HUNYUAN3D_PYTHON",
            "Hunyuan3D",
        )
        job_id = str(request.get("job_id"))
        output_dir = Path(request.get("output_dir") or self.output_dir / job_id)
        output_dir.mkdir(parents=True, exist_ok=True)
        views = {
            key: value
            for key, value in (request.get("views") or {}).items()
            if key in HUNYUAN_VIEW_KEYS and value
        }
        if "front" not in views:
            raise ProviderError("Hunyuan3D-2mv には front 画像が必要です。")
        payload = {
            "views": views,
            "output_dir": str(output_dir),
            "model_dir": str(self.model_dir),
            "params": request.get("params") or {},
        }
        completed = await asyncio.to_thread(
            run_worker_job,
            job_id,
            python_exe,
            [str(self._worker_script()), "generate"],
            payload,
            int(request.get("timeout_seconds", 1800)),
            {
                "MODELFORGE_HUNYUAN3D_ROOT": os.environ.get(
                    "MODELFORGE_HUNYUAN3D_ROOT",
                    "",
                )
            },
        )
        if completed.returncode != 0:
            raise ProviderError(
                "Hunyuan3D Worker が失敗しました: "
                + (completed.stderr or completed.stdout).strip()
            )
        result = json.loads(completed.stdout)
        result["job_id"] = job_id
        self._jobs[job_id] = result
        return result

    async def get_job_status(self, job_id: str) -> dict[str, Any]:
        return self._jobs.get(job_id) or {"job_id": job_id, "status": "unknown"}

    async def cancel(self, job_id: str) -> dict[str, Any]:
        # プロセス停止待ちでイベントループを塞がない。
        stopped = await asyncio.to_thread(cancel_worker, job_id)
        return {"job_id": job_id, "status": "cancelled", "stopped": stopped}
