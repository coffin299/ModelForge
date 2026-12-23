"""実モデルなしで経路を確かめるテスト専用の代役。アプリ本体には含めない。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import uuid4

from modelforge.image.providers.base import ImageGenerationProvider
from modelforge.image.router import ProviderRouter
from modelforge.prompt.providers.base import PromptEnhancementProvider
from modelforge.prompt.schema import VIEW_KEYS
from modelforge.threed.providers.base import ThreeDGenerationProvider
from modelforge.threed.router import ThreeDProviderRouter
from tests.samples import write_cube_fbx, write_cube_glb, write_solid_png

# テストで代役を指定する Provider ID。
FAKE_ID = "fake"


class FakeImageProvider(ImageGenerationProvider):
    """常に小さな PNG を返す画像生成の代役。"""

    provider_id = FAKE_ID
    provider_type = FAKE_ID
    # GPU を使わないので VRAM の実測確認をしない。
    uses_local_vram = False

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self._jobs: dict[str, dict[str, Any]] = {}
        # ロード状態を追跡し、eject 経路を検証できるようにする。
        self.loaded = False

    async def get_status(self) -> dict[str, Any]:
        return {"provider_id": self.provider_id, "available": True, "detail": "test"}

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
                "model_id": "fake-checkpoint",
                "name": "Fake Checkpoint",
                "model_type": "checkpoint",
                "architecture": "unknown",
            }
        ]

    async def generate(self, request: dict[str, Any]) -> dict[str, Any]:
        # ジョブ ID が無ければ採番する。
        job_id = str(request.get("job_id") or uuid4().hex)
        image_path = self.output_dir / job_id / "result.png"
        # 実ファイルを書き、保存と履歴の経路を通す。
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
        # 状態照会のために結果を覚える。
        self._jobs[job_id] = result
        return result

    async def get_job_status(self, job_id: str) -> dict[str, Any]:
        return self._jobs.get(job_id, {"job_id": job_id, "status": "unknown"})

    async def cancel(self, job_id: str) -> dict[str, Any]:
        current = self._jobs.get(job_id, {"job_id": job_id})
        # 代役は即座に停止できる。
        current["status"] = "cancelled"
        self._jobs[job_id] = current
        return current

    async def load_model(self, config: dict[str, Any] | None = None) -> dict[str, Any]:
        # 順次ロードの状態だけを持つ。
        self.loaded = True
        return {"provider_id": self.provider_id, "loaded": True, "detail": config or {}}

    async def unload_model(self) -> dict[str, Any]:
        # 使用後に常駐を解除したことをテストから確認できるようにする。
        self.loaded = False
        return {"provider_id": self.provider_id, "loaded": False, "ejected": True}


class FakeThreeDProvider(ThreeDGenerationProvider):
    """立方体 GLB / FBX を返す 3D 生成の代役。"""

    provider_id = FAKE_ID
    provider_type = FAKE_ID
    # GPU を使わないので VRAM 要件と実測確認を省く。
    uses_local_vram = False

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self._jobs: dict[str, dict[str, Any]] = {}
        # ロード状態を追跡し、eject 経路を検証できるようにする。
        self.loaded = False

    async def get_status(self) -> dict[str, Any]:
        return {"provider_id": self.provider_id, "available": True, "detail": "test"}

    async def get_capabilities(self) -> dict[str, Any]:
        return {
            "multiview": True,
            "single_image": True,
            "texture": False,
            "cancel": True,
            "inputs": ["front", "left", "right", "back"],
            "outputs": ["glb", "fbx"],
        }

    async def list_models(self) -> list[dict[str, Any]]:
        return [
            {
                "model_id": "fake-3d",
                "name": "Fake 3D",
                "provider": self.provider_id,
            }
        ]

    async def generate(self, request: dict[str, Any]) -> dict[str, Any]:
        job_id = str(request.get("job_id") or FAKE_ID)
        # 出力先の指定があれば従う。
        output_dir = Path(request.get("output_dir") or self.output_dir / job_id)
        output_dir.mkdir(parents=True, exist_ok=True)
        glb_path = output_dir / "original_mesh.glb"
        fbx_path = output_dir / "original_mesh.fbx"
        # 実ファイルを書き、検査と Artifact 登録の経路を通す。
        glb_stats = write_cube_glb(glb_path)
        fbx_stats = write_cube_fbx(fbx_path)
        # 生成中はロード済みとして扱う。
        self.loaded = True
        result = {
            "job_id": job_id,
            "status": "completed",
            "mesh_path": str(glb_path),
            "fbx_path": str(fbx_path),
            "preview_path": str(glb_path),
            "stats": glb_stats,
            "fbx_stats": fbx_stats,
            "textures": [],
            "warnings": ["テスト出力であり、実キャラクター形状ではありません。"],
        }
        self._jobs[job_id] = result
        return result

    async def get_job_status(self, job_id: str) -> dict[str, Any]:
        return self._jobs.get(job_id) or {"job_id": job_id, "status": "unknown"}

    async def cancel(self, job_id: str) -> dict[str, Any]:
        current = self._jobs.get(job_id) or {"job_id": job_id}
        # 代役は即座に停止できる。
        current["status"] = "cancelled"
        self._jobs[job_id] = current
        return current

    async def load_model(self, config: dict[str, Any] | None = None) -> dict[str, Any]:
        # 順次ロードの状態だけを持つ。
        self.loaded = True
        return {"provider_id": self.provider_id, "loaded": True, "detail": config or {}}

    async def unload_model(self) -> dict[str, Any]:
        # 使用後に常駐を解除したことをテストから確認できるようにする。
        self.loaded = False
        return {"provider_id": self.provider_id, "loaded": False, "ejected": True}


class FakePromptProvider(PromptEnhancementProvider):
    """ユーザー入力を各ビューへ残した JSON を返す LLM の代役。"""

    provider_id = FAKE_ID
    # GPU を使わないので VRAM の実測確認をしない。
    uses_local_vram = False

    def __init__(self, fail: bool = False, invalid_json: bool = False) -> None:
        self.fail = fail
        self.invalid_json = invalid_json
        self.loaded = True

    async def get_status(self) -> dict[str, Any]:
        # 停止状態の指定があれば利用不可を返す。
        if self.fail:
            return {"provider_id": self.provider_id, "available": False}
        return {"provider_id": self.provider_id, "available": True, "loaded": self.loaded}

    async def load_model(self, config: dict[str, Any]) -> dict[str, Any]:
        self.loaded = True
        return {"loaded": True}

    async def unload_model(self) -> dict[str, Any]:
        self.loaded = False
        return {"loaded": False, "ejected": True, "provider_id": self.provider_id}

    async def enhance(self, request: dict[str, Any]) -> str:
        # LLM 停止を再現する。
        if self.fail:
            raise RuntimeError("LLM is stopped")
        # 壊れた応答を再現する。
        if self.invalid_json:
            return "not-json"
        user_input = str(request.get("user_input") or "unknown character")
        # 全ビューに入力を残した指示を作る。
        views = {
            view_id: {
                "description": f"{view_id} view of {user_input}",
                "positive_prompt": (
                    f"{user_input}, {view_id} view, character sheet, "
                    "plain background, even lighting"
                ),
                "negative_prompt": (
                    "different character identity, different clothing, "
                    "cropped feet, extra limbs, watermark"
                ),
            }
            for view_id in VIEW_KEYS
        }
        payload = {
            "character_identity": {
                "name": "",
                "species": "unknown",
                "body_description": "unknown",
                "hair": user_input,
                "eyes": "unknown",
                "face": "unknown",
                "outfit": "unknown",
                "accessories": [],
                "distinctive_features": [],
                "asymmetry": [],
                "unknown_features": ["species", "eyes", "outfit"],
            },
            "global_generation_settings": {
                "style": "clean character model sheet",
                "background": "plain white or neutral background",
                "lighting": "even lighting",
                "camera": "orthographic-like",
                "pose": "neutral standing pose",
                "consistency_rules": ["same identity across views"],
            },
            "views": views,
            "validation_checklist": ["identity preserved", "all views present"],
            "uncertainties": ["details not provided by user"],
            "warnings": [],
        }
        return json.dumps(payload, ensure_ascii=False)


def fake_llm():
    """API が作る llama.cpp の代わりに、LLM の代役を使う間だけ差し替える。"""
    return patch(
        "modelforge.api.app.LlamaCppPromptProvider",
        lambda *args, **kwargs: FakePromptProvider(),
    )


def install_fake_providers() -> None:
    """ID が fake のときだけ、Router が代役を返すようにする。"""
    image_create = ProviderRouter.create
    threed_create = ThreeDProviderRouter.create

    def create_image(router: ProviderRouter, provider_id: str | None = None):
        # 代役の指定以外は本来の生成に任せる。
        if (provider_id or router.config.image.default_provider) == FAKE_ID:
            return FakeImageProvider(router.config.storage.generated)
        return image_create(router, provider_id)

    def create_threed(router: ThreeDProviderRouter, provider_id: str | None = None):
        # 代役の指定以外は本来の生成に任せる。
        if (provider_id or router.config.threed.default_provider) == FAKE_ID:
            return FakeThreeDProvider(router.config.storage.generated / "threed")
        return threed_create(router, provider_id)

    # テストプロセス内だけで差し替える。
    ProviderRouter.create = create_image
    ThreeDProviderRouter.create = create_threed
