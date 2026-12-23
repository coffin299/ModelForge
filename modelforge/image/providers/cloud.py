"""クラウド生成 Adapter の共通土台。具体サービスは個別実装する。"""

from __future__ import annotations

from typing import Any

from modelforge.errors import ProviderError
from modelforge.image.providers.base import ImageGenerationProvider


class CloudImageProvider(ImageGenerationProvider):
    """未設定クラウド。対応していない機能を対応済みと表示しない。"""

    provider_type = "cloud"
    # 推論はクラウド側で行うので、ローカル VRAM は使わない。
    uses_local_vram = False

    def __init__(self, provider_id: str = "cloud") -> None:
        self.provider_id = provider_id

    async def get_status(self) -> dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "available": False,
            "detail": "クラウド Adapter は未設定です。",
        }

    async def get_capabilities(self) -> dict[str, Any]:
        return {
            "txt2img": False,
            "img2img": False,
            "lora": False,
            "lora_upload": False,
            "cancel": True,
            "reference_images": False,
        }

    async def list_models(self) -> list[dict[str, Any]]:
        return []

    async def generate(self, request: dict[str, Any]) -> dict[str, Any]:
        raise ProviderError("クラウド Provider が未設定のため生成できません。")

    async def get_job_status(self, job_id: str) -> dict[str, Any]:
        return {"job_id": job_id, "status": "unavailable"}

    async def cancel(self, job_id: str) -> dict[str, Any]:
        # 未設定でもキャンセル要求は受け、ローカル GPU を止められるようにする。
        return {
            "job_id": job_id,
            "status": "cancelled",
            "detail": "クラウド Provider は未設定のため、停止対象の生成はありません。",
        }

    async def unload_model(self) -> dict[str, Any]:
        """クラウド Adapter はローカル VRAM を持たない。"""
        return {
            "provider_id": self.provider_id,
            "loaded": False,
            "ejected": True,
            "detail": "クラウド Provider はローカル常駐しません。",
        }
