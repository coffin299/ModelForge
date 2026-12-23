"""Stable Diffusion WebUI Forge への外部接続。"""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path
from typing import Any

import requests

from modelforge.errors import ProviderError
from modelforge.image.providers.base import ImageGenerationProvider
from modelforge.urlmask import mask_url_credentials


class ForgeImageProvider(ImageGenerationProvider):
    """ユーザーが起動した Forge API だけを呼ぶ。Forge 自体はインストールしない。"""

    provider_type = "forge"

    def __init__(
        self,
        base_url: str,
        output_dir: Path,
        timeout_seconds: int = 120,
        api_key: str | None = None,
        provider_id: str = "forge",
    ) -> None:
        self.provider_id = provider_id
        self.base_url = base_url.rstrip("/")
        self.output_dir = output_dir
        self.timeout_seconds = timeout_seconds
        self.api_key = api_key
        # このプロセスが実際にロードを試みたかどうか。
        self._was_loaded = False
        # txt2img 直前の CUDA 使用量。失敗後のロード判定に使う。
        self._cuda_used_before: float | None = None

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        # 認証がある場合だけヘッダへ載せる。値はログに出さない。
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _get(self, path: str) -> Any:
        try:
            response = requests.get(
                f"{self.base_url}{path}",
                headers=self._headers(),
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            raise ProviderError(
                f"Forge に接続できません: {mask_url_credentials(self.base_url)}"
            ) from exc

    def _post(self, path: str, payload: dict[str, Any] | None = None) -> Any:
        try:
            response = requests.post(
                f"{self.base_url}{path}",
                headers=self._headers(),
                json=payload or {},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            if response.content:
                return response.json()
            return {}
        except requests.RequestException as exc:
            raise ProviderError(f"Forge API 呼び出しに失敗しました: {path}") from exc

    async def get_status(self) -> dict[str, Any]:
        try:
            await asyncio.to_thread(self._get, "/sdapi/v1/sd-models")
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
        models = self._get("/sdapi/v1/sd-models")
        results = []
        for item in models:
            title = str(item.get("title") or item.get("model_name") or "unknown")
            results.append(
                {
                    "model_id": title,
                    "name": title,
                    "model_type": "checkpoint",
                    "architecture": "unknown",
                }
            )
        return results

    async def generate(self, request: dict[str, Any]) -> dict[str, Any]:
        if request.get("reference_images"):
            raise ProviderError("Forge は参照画像入力に対応していません。")
        prompt = str(request.get("positive_prompt", ""))
        # Forge はプロンプト内の <lora:name:weight> で LoRA を適用する。
        for item in request.get("lora_stack") or []:
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            prompt = f"{prompt}, <lora:{name}:{float(item.get('weight', 1.0))}>"
        payload = {
            "prompt": prompt,
            "negative_prompt": request.get("negative_prompt", ""),
            "steps": int(request.get("steps", 20)),
            "cfg_scale": float(request.get("cfg", 7)),
            "width": int(request.get("width", 512)),
            "height": int(request.get("height", 512)),
            "seed": int(request.get("seed", -1)),
        }
        # Sampler 指定がある場合だけ Forge へ渡す。
        if request.get("sampler"):
            payload["sampler_name"] = str(request["sampler"])
        override = {}
        # Checkpoint 指定がある場合だけ上書きする。未指定なら Forge 側の選択を使う。
        if request.get("checkpoint"):
            override["sd_model_checkpoint"] = request["checkpoint"]
        # VAE 指定がある場合だけ上書きする。
        if request.get("vae"):
            override["sd_vae"] = request["vae"]
        if override:
            payload["override_settings"] = override
        # 失敗後にロード有無を比べるため、生成前の使用量を残す。
        self._cuda_used_before = await asyncio.to_thread(self._cuda_used_mb)
        # 同期 HTTP でイベントループを止めない。
        try:
            data = await asyncio.to_thread(self._post, "/sdapi/v1/txt2img", payload)
        except ProviderError as exc:
            # Checkpoint ロード後の OOM などは未ロードと区別する。
            if await asyncio.to_thread(self._probe_loaded_after_failure, str(exc)):
                self._was_loaded = True
            raise
        # POST が通った時点で Checkpoint が載ったとみなす。
        self._was_loaded = True
        images = data.get("images") or []
        if not images:
            raise ProviderError("Forge が画像を返しませんでした。")
        job_id = str(request.get("job_id"))
        image_path = self.output_dir / job_id / "result.png"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(base64.b64decode(images[0].split(",", 1)[-1]))
        return {
            "job_id": job_id,
            "status": "completed",
            "progress": 1.0,
            "image_path": str(image_path),
            "seed": request.get("seed"),
            "provider_id": self.provider_id,
            "info": data.get("info"),
        }

    async def get_job_status(self, job_id: str) -> dict[str, Any]:
        progress = self._get("/sdapi/v1/progress")
        return {
            "job_id": job_id,
            "status": "running" if progress.get("progress") else "unknown",
            "progress": progress.get("progress", 0),
        }

    async def cancel(self, job_id: str) -> dict[str, Any]:
        await asyncio.to_thread(self._post, "/sdapi/v1/interrupt")
        return {"job_id": job_id, "status": "cancelled"}

    async def load_model(self, config: dict[str, Any] | None = None) -> dict[str, Any]:
        """前回 eject した Checkpoint を Forge 側へ戻す。"""
        status = await self.get_status()
        # 未接続なら載せていない。finish で halt しない。
        if not status.get("available"):
            raise ProviderError(status.get("detail") or "Forge に接続できません。")
        try:
            # A1111 / Forge 互換の再ロード API を呼ぶ。
            await asyncio.to_thread(self._post, "/sdapi/v1/reload-checkpoint")
            self._was_loaded = True
            return {"provider_id": self.provider_id, "loaded": True, "ejected": False}
        except ProviderError as exc:
            # 再ロード API が無い環境でも、実ロードは generate に任せる。
            return {
                "provider_id": self.provider_id,
                "loaded": False,
                "warning": str(exc),
            }

    async def unload_model(self) -> dict[str, Any]:
        """Forge の Checkpoint を VRAM から外す。"""
        # 一度も載せていなければ、VRAM 減少確認の対象にしない。
        if not self._was_loaded:
            return {
                "provider_id": self.provider_id,
                "loaded": False,
                "ejected": True,
                "not_loaded": True,
                "unload_kind": "not_loaded",
                "detail": "Forge は未ロードのため常駐なしとして扱います。",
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
                    "detail": "Forge は未接続のため常駐なしとして扱います。",
                }
            return {
                "provider_id": self.provider_id,
                "loaded": True,
                "ejected": False,
                "warning": "Forge に接続できず、VRAM 解放を確認できません。",
            }
        try:
            # ユーザーが起動した Forge にだけ unload を依頼する。プロセスは止めない。
            await asyncio.to_thread(self._post, "/sdapi/v1/unload-checkpoint")
            self._was_loaded = False
            return {"provider_id": self.provider_id, "loaded": False, "ejected": True}
        except ProviderError as exc:
            # API が無い場合は解放できたふりをしない。
            return {
                "provider_id": self.provider_id,
                "loaded": True,
                "ejected": False,
                "warning": str(exc),
            }

    def _cuda_used_mb(self) -> float | None:
        """Forge memory API から CUDA 使用量を読む。取れなければ None。"""
        try:
            memory = self._get("/sdapi/v1/memory")
        except ProviderError:
            return None
        if not isinstance(memory, dict):
            return None
        cuda = memory.get("cuda") or {}
        system = cuda.get("system") or cuda
        used = system.get("used")
        # 数値が無ければ比較しない。
        if isinstance(used, (int, float)):
            return float(used)
        return None

    def _probe_loaded_after_failure(self, detail: str) -> bool:
        """生成失敗後に Checkpoint が載った痕跡があるかを見る。"""
        text = detail.lower()
        # ロード後の OOM など、常駐を示す失敗だけを拾う。
        if any(token in text for token in ("out of memory", "cuda", "cudnn", "oom")):
            return True
        used = self._cuda_used_mb()
        # 生成前より十分増えていればロード済みとみなす。
        if (
            used is not None
            and self._cuda_used_before is not None
            and used > self._cuda_used_before + (64 * 1024 * 1024)
        ):
            return True
        try:
            progress = self._get("/sdapi/v1/progress")
        except ProviderError:
            return False
        if not isinstance(progress, dict):
            return False
        state = progress.get("state") or {}
        # ジョブが始まっていれば、少なくともロード処理には入っている。
        return bool(state.get("job") or progress.get("progress"))
