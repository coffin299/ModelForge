"""プロンプトエンハンス LLM Provider の共通インターフェース。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class PromptEnhancementProvider(ABC):
    """画像生成 Provider とは分離した LLM Provider。"""

    provider_id: str
    # このマシンの VRAM を使うか。False なら解放の実測確認をしない。
    uses_local_vram: bool = True

    @abstractmethod
    async def get_status(self) -> dict[str, Any]:
        """接続状態を返す。"""

    @abstractmethod
    async def load_model(self, config: dict[str, Any]) -> dict[str, Any]:
        """モデルをロードする。"""

    @abstractmethod
    async def unload_model(self) -> dict[str, Any]:
        """モデルをアンロードする。"""

    @abstractmethod
    async def enhance(self, request: dict[str, Any]) -> str:
        """エンハンス結果の生テキストを返す。"""
