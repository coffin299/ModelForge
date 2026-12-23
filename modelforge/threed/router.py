"""設定に応じて 3D Provider を選ぶ。"""

from __future__ import annotations

from pathlib import Path

import yaml

from modelforge.config import AppConfig
from modelforge.errors import ProviderError
from modelforge.threed.providers import (
    Hunyuan3DProvider,
    StableFast3DProvider,
    ThreeDGenerationProvider,
)


class ThreeDProviderRouter:
    """登録済み 3D Provider を生成する。"""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def load_definitions(self) -> list[dict]:
        path = self.config.threed.providers_path
        if not path.is_file():
            raise ProviderError("threed_providers.yaml が見つかりません。")
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return list(data.get("providers") or [])

    def create(self, provider_id: str | None = None) -> ThreeDGenerationProvider:
        selected = provider_id or self.config.threed.default_provider
        definitions = {item["id"]: item for item in self.load_definitions()}
        definition = definitions.get(selected)
        if definition is None:
            raise ProviderError(f"未登録の 3D Provider です: {selected}")
        output_dir = self.config.storage.generated / "threed"
        provider_type = definition.get("type")
        if provider_type == "hunyuan3d":
            return Hunyuan3DProvider(
                output_dir,
                self.config.storage.models / "hunyuan3d-2mv",
            )
        if provider_type == "sf3d":
            return StableFast3DProvider(
                output_dir,
                self.config.storage.models / "stable-fast-3d",
            )
        raise ProviderError(f"未対応の 3D Provider type です: {provider_type}")

    def list_provider_ids(self) -> list[str]:
        # 廃止した mock が利用者の YAML に残っていても、一覧全体を失敗させない。
        return [
            item["id"]
            for item in self.load_definitions()
            if item.get("enabled", True) and item.get("type") != "mock"
        ]
