"""3D 生成 Provider の共通インターフェース。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class ThreeDGenerationProvider(ABC):
    """3D 生成エンジン差分を隠す共通 Provider。"""

    provider_id: str
    provider_type: str
    # このマシンの VRAM を使うか。False なら VRAM 要件と実測確認を省く。
    uses_local_vram: bool = True

    @abstractmethod
    async def get_status(self) -> dict[str, Any]:
        """接続状態を返す。"""

    @abstractmethod
    async def get_capabilities(self) -> dict[str, Any]:
        """対応機能を返す。未対応を対応済みと偽らない。"""

    @abstractmethod
    async def list_models(self) -> list[dict[str, Any]]:
        """利用可能なモデル一覧を返す。"""

    @abstractmethod
    async def generate(self, request: dict[str, Any]) -> dict[str, Any]:
        """生成を開始し、結果またはジョブ情報を返す。"""

    @abstractmethod
    async def get_job_status(self, job_id: str) -> dict[str, Any]:
        """Provider 側ジョブ状態を返す。"""

    @abstractmethod
    async def cancel(self, job_id: str) -> dict[str, Any]:
        """生成をキャンセルする。"""

    async def load_model(self, config: dict[str, Any] | None = None) -> dict[str, Any]:
        """モデルをロードする。Worker 型は生成時に別プロセスで載せる。"""
        # 既定は利用可能確認までをロード扱いとする。
        status = await self.get_status()
        return {
            "provider_id": self.provider_id,
            "loaded": bool(status.get("available")),
            "detail": config or {},
        }

    async def unload_model(self) -> dict[str, Any]:
        """モデルを VRAM から外す。Worker 終了後はプロセス側で解放される。"""
        # 独立 Worker は generate 終了でプロセスが落ちるため、ここでは状態だけ返す。
        return {
            "provider_id": self.provider_id,
            "loaded": False,
            "ejected": True,
            "unload_kind": "worker",
        }
