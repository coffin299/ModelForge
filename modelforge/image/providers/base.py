"""画像生成 Provider の共通インターフェース。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class ImageGenerationProvider(ABC):
    """生成エンジン差分を隠す共通 Provider。"""

    provider_id: str
    provider_type: str
    # このマシンの VRAM を使うか。False なら解放の実測確認をしない。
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
        """モデルをロードする。未対応 Provider は何もしない。"""
        # 既定はロード済みとして扱い、実ロードは各 Provider が上書きする。
        return {
            "provider_id": self.provider_id,
            "loaded": True,
            "detail": config or {},
        }

    async def unload_model(self) -> dict[str, Any]:
        """モデルを VRAM から外す。未対応 Provider は成功扱いにしない。"""
        # unload できない場合は ejected: False を返し、呼び出し側が停止できるようにする。
        return {
            "provider_id": self.provider_id,
            "loaded": True,
            "ejected": False,
            "detail": "unload_model が未実装です。",
        }
