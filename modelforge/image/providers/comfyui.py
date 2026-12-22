"""ComfyUI への外部接続。Workflow はこの Adapter 内で管理する。"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

import requests

from modelforge.errors import ProviderError
from modelforge.image.providers.base import ImageGenerationProvider


class ComfyUIImageProvider(ImageGenerationProvider):
    """ユーザーが起動した ComfyUI にだけ接続する。環境は変更しない。"""

    provider_type = "comfyui"

    def __init__(
        self,
        base_url: str,
        output_dir: Path,
        timeout_seconds: int = 120,
        provider_id: str = "comfyui",
    ) -> None:
        self.provider_id = provider_id
        self.base_url = base_url.rstrip("/")
        self.output_dir = output_dir
        self.timeout_seconds = timeout_seconds
        self._jobs: dict[str, dict[str, Any]] = {}

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = requests.request(
                method,
                f"{self.base_url}{path}",
                timeout=self.timeout_seconds,
                **kwargs,
            )
            response.raise_for_status()
            if response.content:
                return response.json()
            return {}
        except requests.RequestException as exc:
            raise ProviderError(f"ComfyUI に接続できません: {self.base_url}") from exc

    async def get_status(self) -> dict[str, Any]:
        try:
            self._request("GET", "/system_stats")
            return {"provider_id": self.provider_id, "available": True}
        except ProviderError as exc:
            return {
                "provider_id": self.provider_id,
                "available": False,
                "detail": str(exc),
            }

    async def get_capabilities(self) -> dict[str, Any]:
        return {
            "txt2img": True,
            "img2img": True,
            "lora": True,
            "cancel": True,
            "reference_images": True,
        }

    async def list_models(self) -> list[dict[str, Any]]:
        # ComfyUI のモデル一覧は環境依存なので、取得失敗時は空配列と unknown を返す。
        try:
            data = self._request("GET", "/object_info/CheckpointLoaderSimple")
        except ProviderError:
            return []
        names = (
            data.get("CheckpointLoaderSimple", {})
            .get("input", {})
            .get("required", {})
            .get("ckpt_name", [[]])[0]
        )
        return [
            {
                "model_id": name,
                "name": name,
                "model_type": "checkpoint",
                "architecture": "unknown",
            }
            for name in names
        ]

    def build_workflow(self, request: dict[str, Any]) -> dict[str, Any]:
        """最小の txt2img Workflow を組み立てる。コアロジックへは出さない。"""
        checkpoint = request.get("checkpoint")
        if not checkpoint:
            raise ProviderError("ComfyUI 生成には checkpoint の指定が必要です。")
        seed = int(request.get("seed", 1))
        return {
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": seed,
                    "steps": int(request.get("steps", 20)),
                    "cfg": float(request.get("cfg", 7)),
                    "sampler_name": request.get("sampler", "euler"),
                    "scheduler": "normal",
                    "denoise": 1,
                    "model": ["4", 0],
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "latent_image": ["5", 0],
                },
            },
            "4": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": checkpoint},
            },
            "5": {
                "class_type": "EmptyLatentImage",
                "inputs": {
                    "width": int(request.get("width", 512)),
                    "height": int(request.get("height", 512)),
                    "batch_size": 1,
                },
            },
            "6": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": request.get("positive_prompt", ""),
                    "clip": ["4", 1],
                },
            },
            "7": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": request.get("negative_prompt", ""),
                    "clip": ["4", 1],
                },
            },
            "8": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["3", 0], "vae": ["4", 2]},
            },
            "9": {
                "class_type": "SaveImage",
                "inputs": {"filename_prefix": "modelforge", "images": ["8", 0]},
            },
        }

    async def generate(self, request: dict[str, Any]) -> dict[str, Any]:
        workflow = self.build_workflow(request)
        client_id = uuid4().hex
        submitted = self._request(
            "POST",
            "/prompt",
            json={"prompt": workflow, "client_id": client_id},
        )
        prompt_id = submitted.get("prompt_id")
        if not prompt_id:
            raise ProviderError("ComfyUI が prompt_id を返しませんでした。")
        job_id = str(request.get("job_id") or prompt_id)
        # 完了待ちは簡易ポーリング。履歴が来るまで結果パスは未確定。
        history = self._request("GET", f"/history/{prompt_id}")
        result = {
            "job_id": job_id,
            "provider_job_id": prompt_id,
            "status": "submitted" if prompt_id not in history else "completed",
            "progress": 0.0 if prompt_id not in history else 1.0,
            "image_path": None,
            "provider_id": self.provider_id,
            "history": history.get(prompt_id),
        }
        self._jobs[job_id] = result
        return result

    async def get_job_status(self, job_id: str) -> dict[str, Any]:
        current = self._jobs.get(job_id)
        if current is None:
            return {"job_id": job_id, "status": "unknown"}
        prompt_id = current.get("provider_job_id")
        history = self._request("GET", f"/history/{prompt_id}")
        if prompt_id in history:
            current["status"] = "completed"
            current["progress"] = 1.0
            current["history"] = history[prompt_id]
        return current

    async def cancel(self, job_id: str) -> dict[str, Any]:
        self._request("POST", "/interrupt")
        current = self._jobs.get(job_id, {"job_id": job_id})
        current["status"] = "cancelled"
        self._jobs[job_id] = current
        return current

    async def load_model(self, config: dict[str, Any] | None = None) -> dict[str, Any]:
        """ComfyUI は次の Workflow 実行時にモデルを再ロードする。"""
        # 接続できるだけ確認し、実ロードは generate に任せる。
        status = await self.get_status()
        return {
            "provider_id": self.provider_id,
            "loaded": bool(status.get("available")),
            "detail": config or {},
        }

    async def unload_model(self) -> dict[str, Any]:
        """ComfyUI のロード済みモデルを VRAM から外す。"""
        try:
            # 公式の /free でモデル解放とキャッシュ解放を依頼する。
            self._request(
                "POST",
                "/free",
                json={"unload_models": True, "free_memory": True},
            )
            return {"provider_id": self.provider_id, "loaded": False, "ejected": True}
        except ProviderError as exc:
            # ComfyUI が止まっている場合は警告として返す。プロセスは止めない。
            return {
                "provider_id": self.provider_id,
                "loaded": True,
                "ejected": False,
                "warning": str(exc),
            }
