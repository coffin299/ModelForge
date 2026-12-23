"""実モデルなしで生成経路を検証する Mock Provider。"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

from modelforge.image.pngutil import write_solid_png
from modelforge.image.providers.base import ImageGenerationProvider


class MockImageProvider(ImageGenerationProvider):
    """常に小さな PNG を返すテスト用 Provider。"""

    provider_id = "mock"
    provider_type = "mock"

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self._jobs: dict[str, dict[str, Any]] = {}
        # Mock でもロード状態を追跡し、eject 経路を検証できるようにする。
        self.loaded = False

    async def get_status(self) -> dict[str, Any]:
        return {"provider_id": self.provider_id, "available": True, "detail": "mock"}

    async def get_capabilities(self) -> dict[str, Any]:
        return {
            "txt2img": True,
            "img2img": False,
            "lora": True,
            "vae": True,
            "cancel": True,
            "reference_images": True,
        }

    async def list_models(self) -> list[dict[str, Any]]:
        return [
            {
                "model_id": "mock-checkpoint",
                "name": "Mock Checkpoint",
                "model_type": "checkpoint",
                "architecture": "unknown",
            }
        ]

    async def generate(self, request: dict[str, Any]) -> dict[str, Any]:
        job_id = str(request.get("job_id") or uuid4().hex)
        image_path = self.output_dir / job_id / "result.png"
        # Mock でも実ファイルを書き、保存と履歴の経路を通す。
        write_solid_png(image_path)
        # 生成中はロード済みとして扱う。
        self.loaded = True
        result = {
            "job_id": job_id,
            "status": "completed",
            "progress": 1.0,
            "image_path": str(image_path),
            "seed": request.get("seed", 1),
            "provider_id": self.provider_id,
        }
        self._jobs[job_id] = result
        return result

    async def get_job_status(self, job_id: str) -> dict[str, Any]:
        return self._jobs.get(job_id, {"job_id": job_id, "status": "unknown"})

    async def cancel(self, job_id: str) -> dict[str, Any]:
        current = self._jobs.get(job_id, {"job_id": job_id})
        current["status"] = "cancelled"
        self._jobs[job_id] = current
        return current

    async def load_model(self, config: dict[str, Any] | None = None) -> dict[str, Any]:
        # Mock は実 VRAM を使わないが、順次ロードの状態だけ持つ。
        self.loaded = True
        return {"provider_id": self.provider_id, "loaded": True, "detail": config or {}}

    async def unload_model(self) -> dict[str, Any]:
        # 使用後に常駐を解除したことをテストから確認できるようにする。
        self.loaded = False
        return {"provider_id": self.provider_id, "loaded": False, "ejected": True}
