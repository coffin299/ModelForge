"""設定に応じて画像生成 Provider を選ぶ。"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

from modelforge.config import AppConfig
from modelforge.errors import ProviderError
from modelforge.image.providers import (
    CloudImageProvider,
    ComfyUIImageProvider,
    DiffusersWorkerProvider,
    ForgeImageProvider,
    ImageGenerationProvider,
)


class ProviderRouter:
    """登録済み Provider を生成する。"""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def load_definitions(self) -> list[dict]:
        path = self.config.image.providers_path
        if not path.is_file():
            raise ProviderError("image_providers.yaml が見つかりません。")
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return list(data.get("providers") or [])

    def create(self, provider_id: str | None = None) -> ImageGenerationProvider:
        selected = provider_id or self.config.image.default_provider
        definitions = {item["id"]: item for item in self.load_definitions()}
        definition = definitions.get(selected)
        if definition is None:
            raise ProviderError(f"未登録の Provider です: {selected}")
        output_dir = self.config.storage.generated
        provider_type = definition.get("type")
        if provider_type == "forge":
            base_url = os.environ.get("MODELFORGE_FORGE_URL") or definition.get("base_url")
            return ForgeImageProvider(
                str(base_url),
                output_dir,
                timeout_seconds=int(definition.get("timeout_seconds", 120)),
                api_key=os.environ.get("MODELFORGE_FORGE_API_KEY") or None,
            )
        if provider_type == "comfyui":
            base_url = os.environ.get("MODELFORGE_COMFYUI_URL") or definition.get("base_url")
            return ComfyUIImageProvider(
                str(base_url),
                output_dir,
                timeout_seconds=int(definition.get("timeout_seconds", 120)),
            )
        if provider_type == "diffusers":
            return DiffusersWorkerProvider(output_dir)
        if provider_type == "cloud":
            return CloudImageProvider()
        raise ProviderError(f"未対応の Provider type です: {provider_type}")

    def list_provider_ids(self) -> list[str]:
        # 廃止した mock が利用者の YAML に残っていても、一覧全体を失敗させない。
        return [
            item["id"]
            for item in self.load_definitions()
            if item.get("enabled", True) and item.get("type") != "mock"
        ]
