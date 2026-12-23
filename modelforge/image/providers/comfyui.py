"""ComfyUI への外部接続。Workflow はこの Adapter 内で管理する。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from uuid import uuid4

import requests

from modelforge.errors import ProviderError
from modelforge.image.providers.base import ImageGenerationProvider
from modelforge.urlmask import mask_url_credentials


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
        # キャンセル済みジョブ。ポーリングを打ち切るために使う。
        self._cancelled: set[str] = set()
        # このプロセスが実際にロードを試みたかどうか。
        self._was_loaded = False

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
            raise ProviderError(
                f"ComfyUI に接続できません: {mask_url_credentials(self.base_url)}"
            ) from exc

    async def get_status(self) -> dict[str, Any]:
        try:
            await asyncio.to_thread(self._request, "GET", "/system_stats")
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
            "img2img": False,
            "lora": True,
            "vae": True,
            "cancel": True,
            "reference_images": False,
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
        if request.get("reference_images"):
            raise ProviderError("この ComfyUI Workflow は参照画像入力に対応していません。")
        seed = int(request.get("seed", 1))
        workflow: dict[str, Any] = {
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
        }
        model_src = ["4", 0]
        clip_src = ["4", 1]
        vae_src = ["4", 2]
        next_id = 10
        # LoRA は Checkpoint の後ろへ順に繋ぐ。
        for item in request.get("lora_stack") or []:
            node_id = str(next_id)
            next_id += 1
            path_name = Path(str(item.get("path") or "")).name
            # ComfyUI は拡張子付きファイル名を要求することが多い。
            lora_name = path_name or str(item.get("name") or "")
            workflow[node_id] = {
                "class_type": "LoraLoader",
                "inputs": {
                    "lora_name": lora_name,
                    "strength_model": float(item.get("weight", 1.0)),
                    "strength_clip": float(item.get("weight", 1.0)),
                    "model": model_src,
                    "clip": clip_src,
                },
            }
            model_src = [node_id, 0]
            clip_src = [node_id, 1]
        if request.get("vae"):
            vae_id = str(next_id)
            next_id += 1
            workflow[vae_id] = {
                "class_type": "VAELoader",
                "inputs": {"vae_name": str(request["vae"])},
            }
            vae_src = [vae_id, 0]
        workflow["6"] = {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": request.get("positive_prompt", ""),
                "clip": clip_src,
            },
        }
        workflow["7"] = {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": request.get("negative_prompt", ""),
                "clip": clip_src,
            },
        }
        workflow["3"] = {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": int(request.get("steps", 20)),
                "cfg": float(request.get("cfg", 7)),
                "sampler_name": request.get("sampler", "euler"),
                "scheduler": "normal",
                "denoise": 1,
                "model": model_src,
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        }
        workflow["8"] = {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["3", 0], "vae": vae_src},
        }
        workflow["9"] = {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "modelforge", "images": ["8", 0]},
        }
        return workflow

    async def generate(self, request: dict[str, Any]) -> dict[str, Any]:
        job_id = str(request.get("job_id") or "")
        # キャンセル済みなら /prompt を送らない。
        if job_id and job_id in self._cancelled:
            raise ProviderError("ComfyUI の生成はキャンセルされました。")
        workflow = self.build_workflow(request)
        client_id = uuid4().hex
        submitted = await asyncio.to_thread(
            self._request,
            "POST",
            "/prompt",
            json={"prompt": workflow, "client_id": client_id},
        )
        # /prompt が通った時点で、ComfyUI 側がモデルを載せたとみなす。
        self._was_loaded = True
        prompt_id = submitted.get("prompt_id")
        if not prompt_id:
            raise ProviderError("ComfyUI が prompt_id を返しませんでした。")
        job_id = str(request.get("job_id") or prompt_id)
        # POST 中にキャンセルされた場合は、登録後にもう一度 interrupt する。
        if job_id in self._cancelled:
            await asyncio.to_thread(self._request, "POST", "/interrupt")
            raise ProviderError("ComfyUI の生成はキャンセルされました。")
        # キャンセル API が見つけられるよう、待ち始める前に記録する。
        self._jobs[job_id] = {
            "job_id": job_id,
            "provider_job_id": prompt_id,
            "status": "running",
        }
        history: dict[str, Any] = {}
        # 完了するまで待ち、途中で /free しない。キャンセルならすぐ戻る。
        for _ in range(max(1, self.timeout_seconds)):
            if job_id in self._cancelled:
                raise ProviderError("ComfyUI の生成はキャンセルされました。")
            history = await asyncio.to_thread(self._request, "GET", f"/history/{prompt_id}")
            if prompt_id in history:
                break
            await asyncio.sleep(1)
        if job_id in self._cancelled:
            raise ProviderError("ComfyUI の生成はキャンセルされました。")
        if prompt_id not in history:
            raise ProviderError("ComfyUI の生成がタイムアウトしました。")
        result = {
            "job_id": job_id,
            "provider_job_id": prompt_id,
            "status": "completed",
            "progress": 1.0,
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
        # ポーリング側が最大 timeout まで待たないよう、先に旗を立てる。
        self._cancelled.add(job_id)
        await asyncio.to_thread(self._request, "POST", "/interrupt")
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
        # 一度も載せていなければ、VRAM 減少確認の対象にしない。
        if not self._was_loaded:
            return {
                "provider_id": self.provider_id,
                "loaded": False,
                "ejected": True,
                "not_loaded": True,
                "unload_kind": "not_loaded",
                "detail": "ComfyUI は未ロードのため常駐なしとして扱います。",
            }
        status = await self.get_status()
        # 未接続かつ未ロードなら、常駐モデルは無い。
        if not status.get("available"):
            if not self._was_loaded:
                return {
                    "provider_id": self.provider_id,
                    "loaded": False,
                    "ejected": True,
                    "not_loaded": True,
                    "unload_kind": "not_loaded",
                    "detail": "ComfyUI は未接続のため常駐なしとして扱います。",
                }
            return {
                "provider_id": self.provider_id,
                "loaded": True,
                "ejected": False,
                "warning": "ComfyUI に接続できず、VRAM 解放を確認できません。",
            }
        try:
            # 公式の /free でモデル解放とキャッシュ解放を依頼する。
            await asyncio.to_thread(
                self._request,
                "POST",
                "/free",
                json={"unload_models": True, "free_memory": True},
            )
            self._was_loaded = False
            return {"provider_id": self.provider_id, "loaded": False, "ejected": True}
        except ProviderError as exc:
            # 解放 API が失敗したら成功扱いにしない。プロセスは止めない。
            return {
                "provider_id": self.provider_id,
                "loaded": True,
                "ejected": False,
                "warning": str(exc),
            }
