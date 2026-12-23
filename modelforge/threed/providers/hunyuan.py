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
        # 生成前キャンセルを generate 側でも見る。
        self._cancelled: set[str] = set()

    def _worker_script(self) -> Path:
        return Path(__file__).resolve().parents[2] / "workers" / "hunyuan3d_worker.py"

    async def get_status(self) -> dict[str, Any]:
        return await self._probe_status(None)

    async def _probe_status(self, job_id: str | None) -> dict[str, Any]:
        python_exe = os.environ.get("MODELFORGE_HUNYUAN3D_PYTHON", "").strip()
        if not python_exe:
            return {
                "provider_id": self.provider_id,
                "available": False,
                "detail": (
                    "MODELFORGE_HUNYUAN3D_PYTHON が未設定です。"
                    "docs/models/README.md の「Hunyuan3D の実行環境」の手順で用意し、"
                    "設定画面の「Hunyuan3D Python」と「Hunyuan3D Root」を指定してください。"
                ),
            }
        try:
            extra_env = {
                "MODELFORGE_HUNYUAN3D_ROOT": os.environ.get(
                    "MODELFORGE_HUNYUAN3D_ROOT",
                    "",
                )
            }
            # 同期 Worker 確認でイベントループを塞がない。ジョブ中はキャンセル可能にする。
            if job_id:
                completed = await asyncio.to_thread(
                    run_worker_job,
                    job_id,
                    python_exe,
                    [str(self._worker_script()), "status"],
                    None,
                    20,
                    extra_env,
                )
            else:
                completed = await asyncio.to_thread(
                    run_worker,
                    python_exe,
                    [str(self._worker_script()), "status"],
                    None,
                    20,
                    extra_env,
                )
        except ProviderError as exc:
            if job_id and job_id in self._cancelled:
                raise ProviderError("Hunyuan3D の生成はキャンセルされました。") from exc
            return {
                "provider_id": self.provider_id,
                "available": False,
                "detail": str(exc),
            }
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

    async def load_model(self, config: dict[str, Any] | None = None) -> dict[str, Any]:
        """利用可否を確認する。ジョブ ID があれば status Worker をキャンセル可能にする。"""
        job_id = str((config or {}).get("job_id") or "")
        # 確認前にキャンセル済みなら Worker を起動しない。
        if job_id and job_id in self._cancelled:
            raise ProviderError("Hunyuan3D の生成はキャンセルされました。")
        status = await self._probe_status(job_id or None)
        if job_id and job_id in self._cancelled:
            raise ProviderError("Hunyuan3D の生成はキャンセルされました。")
        return {
            "provider_id": self.provider_id,
            "loaded": bool(status.get("available")),
            "detail": config or {},
        }

    async def generate(self, request: dict[str, Any]) -> dict[str, Any]:
        job_id = str(request.get("job_id"))
        # status 確認前にキャンセル済みなら Worker を起動しない。
        if job_id in self._cancelled:
            raise ProviderError("Hunyuan3D の生成はキャンセルされました。")
        status = await self._probe_status(job_id)
        if job_id in self._cancelled:
            raise ProviderError("Hunyuan3D の生成はキャンセルされました。")
        if not status.get("available"):
            raise ProviderError(str(status.get("detail") or "Hunyuan3D を利用できません。"))
        python_exe = require_worker_python(
            "MODELFORGE_HUNYUAN3D_PYTHON",
            "Hunyuan3D",
        )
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
        if job_id in self._cancelled:
            raise ProviderError("Hunyuan3D の生成はキャンセルされました。")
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
        self._cancelled.add(job_id)
        stopped = await asyncio.to_thread(cancel_worker, job_id)
        # 止まっていないのに cancelled と申告しない。
        status = "cancelled" if stopped else "cancelling"
        return {"job_id": job_id, "status": status, "stopped": stopped}
