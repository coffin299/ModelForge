"""実モデルなしで 3D 経路を検証する Mock Provider。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modelforge.threed.meshutil import write_cube_fbx, write_cube_glb
from modelforge.threed.providers.base import ThreeDGenerationProvider


class MockThreeDProvider(ThreeDGenerationProvider):
    """立方体 GLB / FBX を返すテスト用 Provider。"""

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
                "model_id": "mock-3d",
                "name": "Mock 3D",
                "provider": self.provider_id,
            }
        ]

    async def generate(self, request: dict[str, Any]) -> dict[str, Any]:
        job_id = str(request.get("job_id") or "mock")
        output_dir = Path(request.get("output_dir") or self.output_dir / job_id)
        output_dir.mkdir(parents=True, exist_ok=True)
        glb_path = output_dir / "original_mesh.glb"
        fbx_path = output_dir / "original_mesh.fbx"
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
            "warnings": ["Mock 出力であり、実キャラクター形状ではありません。"],
        }
        self._jobs[job_id] = result
        return result

    async def get_job_status(self, job_id: str) -> dict[str, Any]:
        return self._jobs.get(job_id) or {"job_id": job_id, "status": "unknown"}

    async def cancel(self, job_id: str) -> dict[str, Any]:
        current = self._jobs.get(job_id) or {"job_id": job_id}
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
