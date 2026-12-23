"""生成ジョブの実行、履歴、結果保存。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from modelforge.character.service import CharacterService
from modelforge.config import AppConfig
from modelforge.db.store import Database, new_id, utc_now
from modelforge.errors import ProviderError
from modelforge.gpu.manager import GpuResourceManager
from modelforge.gpu.residency import ModelResidencyController
from modelforge.image.jobs import JobScheduler
from modelforge.image.router import ProviderRouter
from modelforge.lora.service import LoraService
from modelforge.prompt.composer import PromptComposer
from modelforge.prompt.schema import validate_prompt_payload
from modelforge.threed.inputs import inspect_image
from modelforge.threed.providers.worker import wait_for_workers
from modelforge.ui_prefs import (
    IMAGE_MODEL_SUFFIXES,
    looks_like_filesystem_path,
    provider_model_name,
    resolve_model_file,
    save_ui_prefs,
)


class GenerationManager:
    """Provider、LoRA、Prompt を束ねて生成する。"""

    def __init__(
        self,
        config: AppConfig,
        db: Database,
        gpu: GpuResourceManager,
        characters: CharacterService,
        loras: LoraService,
        residency: ModelResidencyController | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self.gpu = gpu
        self.characters = characters
        self.loras = loras
        self.router = ProviderRouter(config)
        self.jobs = JobScheduler(db)
        self.composer = PromptComposer()
        # 実行中キャンセルで Provider へ割り込むために保持する。
        self._active_provider = None
        self._active_job_id = None
        # 共有されていなければ、この Manager 専用の常駐制御を作る。
        self.residency = residency or ModelResidencyController(
            gpu,
            eject_after_use=config.image.eject_after_use,
            settle_ms=config.image.vram_settle_ms,
        )

    async def generate_now(self, request: dict[str, Any]) -> dict[str, Any]:
        provider_id = str(request.get("provider_id") or self.config.image.default_provider)
        provider = self.router.create(provider_id)
        request = dict(request)
        request["checkpoint"] = self._normalize_model_ref(
            request.get("checkpoint"),
            IMAGE_MODEL_SUFFIXES,
        )
        request["vae"] = self._normalize_model_ref(
            request.get("vae"),
            IMAGE_MODEL_SUFFIXES,
        )
        saved: dict[str, str] = {}
        # 指定があった項目だけ残し、未指定で既存選択を消さない。
        if request.get("checkpoint"):
            saved["checkpoint_path"] = str(request["checkpoint"])
        if request.get("vae"):
            saved["vae_path"] = str(request["vae"])
        if saved:
            save_ui_prefs(self.config, saved)
        previous_id = self.residency.last_provider_ids.get("image")
        # 切替前の Provider ID を残し、ロード前 eject に使う。
        if previous_id:
            self.residency.last_provider_ids["image:previous"] = previous_id
        # 後続の eject が同じ画像 Provider を外せるように記録する。
        self.residency.last_provider_ids["image"] = provider_id
        capabilities = await provider.get_capabilities()
        prepared_loras = self.loras.prepare_stack(
            list(request.get("lora_stack") or []),
            capabilities,
        )
        identity_lock = {}
        character_id = str(request.get("character_id") or "").strip()
        if character_id:
            # 存在しないキャラクターでは生成しない。
            self.characters.get(character_id)
            identity_lock = self.characters.get_locks(character_id)
        llm_payload = request.get("llm_payload") or {}
        if llm_payload:
            # 未検証の LLM JSON は Provider へ渡さない。
            validate_prompt_payload(llm_payload)
        composed = self.composer.compose(
            {
                "llm_payload": llm_payload,
                "identity_lock": identity_lock,
                "user_input": request.get("user_input") or request.get("positive_prompt") or "",
                "fixed_positive": request.get("fixed_positive", ""),
                "fixed_negative": request.get("fixed_negative", ""),
                "user_negative": request.get("negative_prompt", ""),
                "prompt_format": request.get("prompt_format", "hybrid"),
                "auto_negative": request.get(
                    "auto_negative",
                    self.config.image.auto_negative,
                ),
                "view_id": request.get("view_id", "front"),
                "trigger_words": prepared_loras["trigger_words"],
            }
        )
        job_id = str(request.get("job_id") or new_id("job"))
        if self.db.get_job(job_id) is None:
            self.db.insert_job(job_id, "image", provider_id, request)
        # 旧 Worker が残っていれば、次モデルを載せる前に死亡を待つ。
        if not await asyncio.to_thread(wait_for_workers):
            raise ProviderError("旧 Worker が停止していないため、次のモデルを載せません。")
        # 他役割のモデルを eject してから画像モデルを載せる。
        await self.residency.prepare(
            "image",
            required_mb=request.get("required_mb") or self.config.image.required_free_mb,
            eject_after_use=request.get("eject_after_use"),
        )
        owner = None
        eject_event = None
        result: dict[str, Any] | None = None
        self._active_provider = provider
        self._active_job_id = job_id
        try:
            # prepare 成功後に所有権を取る。失敗しても finally でロックを返す。
            owner = self.gpu.acquire("image")
            self.residency.bind_owner(owner)
            status = await provider.get_status()
            if not status.get("available"):
                raise ProviderError(
                    status.get("detail") or f"Provider を利用できません: {provider_id}"
                )
            if self.jobs.is_cancelled(job_id):
                raise ProviderError("画像生成はキャンセルされました。")
            # 同役割の旧 Provider が残っていれば、ロード前に外す。
            resident = self.residency._residents.get("image")
            if resident is not None and resident is not provider:
                await self.residency.adopt("image", provider)
            # 前回 eject 済みなら、ここで再ロードする。
            await provider.load_model({"checkpoint": request.get("checkpoint")})
            await self.residency.adopt("image", provider)
            generate_request = dict(request)
            generate_request.update(
                {
                    "job_id": job_id,
                    # Composer 結果を正とし、生の positive_prompt で上書きしない。
                    "positive_prompt": composed["positive_prompt"],
                    "negative_prompt": composed["negative_prompt"]
                    or request.get("negative_prompt")
                    or "",
                    "lora_stack": prepared_loras["lora_stack"],
                    # Forge / ComfyUI にはパスではなくファイル名を渡す。
                    "checkpoint": provider_model_name(
                        request.get("checkpoint"),
                        provider_id,
                    ),
                    "vae": provider_model_name(request.get("vae"), provider_id),
                }
            )
            # LoRA 適用失敗を握りつぶさない。Provider が失敗したら例外にする。
            if prepared_loras["lora_stack"] and not capabilities.get("lora"):
                raise ProviderError("LoRA を適用できない Provider です。")
            if request.get("vae") and not capabilities.get("vae", True):
                raise ProviderError("VAE を適用できない Provider です。")
            if request.get("reference_images") and not capabilities.get("reference_images"):
                raise ProviderError("参照画像を適用できない Provider です。")
            result = await provider.generate(generate_request)
            # 生成直後の使用量をピークとして残し、eject 判定に使う。
            self.residency.note_usage("image")
            if self.jobs.is_cancelled(job_id):
                await provider.cancel(job_id)
                raise ProviderError("画像生成はキャンセルされました。")
            image_path = result.get("image_path")
            # 切断 PNG などを完成扱いにしない。
            if image_path:
                info = inspect_image(Path(image_path))
                if not info.get("ok"):
                    raise ProviderError("生成画像が壊れているか、途中で切れています。")
            result_id = new_id("result")
            applied = (
                bool(image_path)
                and result.get("status") == "completed"
            )
            metadata = {
                "provider_id": provider_id,
                "checkpoint": request.get("checkpoint"),
                "checkpoint_path": request.get("checkpoint"),
                # 画像が確定したときだけ適用済みとして記録する。
                "vae": request.get("vae") if applied else None,
                "seed": result.get("seed", request.get("seed")),
                "steps": request.get("steps"),
                "cfg": request.get("cfg"),
                "width": request.get("width"),
                "height": request.get("height"),
                "lora_stack": prepared_loras["lora_stack"] if applied else [],
                "positive_prompt": generate_request["positive_prompt"],
                "negative_prompt": generate_request["negative_prompt"],
                "warnings": composed["warnings"] + prepared_loras["warnings"],
            }
            if result.get("image_path"):
                self.db.execute(
                    """
                    INSERT INTO generation_results (
                        result_id, job_id, image_path, metadata_json, approved, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        result_id,
                        job_id,
                        result["image_path"],
                        json.dumps(metadata, ensure_ascii=False),
                        None,
                        utc_now(),
                    ),
                )
            self.db.update_job(job_id, status=result.get("status", "completed"), progress=1.0)
            result["result_id"] = result_id
            result["metadata"] = metadata
            return result
        except Exception as exc:
            # キャンセル完了は Worker 停止後に確定する。失敗だけ先に記録する。
            if not self.jobs.is_cancelled(job_id):
                self.db.update_job(job_id, status="failed", error_message=str(exc))
            raise
        finally:
            # Worker が死ぬ前にロックを返すと、次モデルと二重常駐し得る。
            workers_stopped = await asyncio.to_thread(wait_for_workers)
            finish_token = owner or self.residency._owner_token
            # 使用後に画像モデルを VRAM から外し、次工程へ渡す。キャンセル時も必ず外す。
            try:
                if not workers_stopped:
                    # 次 prepare は halt で拒否する。ロックだけは finally の finish で返す。
                    self.residency._halt("Worker が停止していないため Scheduler を止めます。")
                eject_event = await self.residency.finish(
                    "image",
                    provider,
                    owner_token=finish_token,
                )
            finally:
                # Worker が残っている間は GPU 役割を残し、次ジョブを開始させない。
                if owner and workers_stopped:
                    self.gpu.release("image", owner)
                self._active_provider = None
                self._active_job_id = None
            if self.jobs.is_cancelled(job_id):
                # 止まっていないのに cancelled と申告しない。
                self.db.update_job(
                    job_id,
                    status="cancelled" if workers_stopped else "cancelling",
                )
            if not workers_stopped:
                raise ProviderError("Worker が停止していないため GPU ロックを解放しません。")
            if result is not None:
                result["residency"] = {
                    "role": "image",
                    "ejected": bool(eject_event and eject_event.get("ejected", True)),
                    "event": eject_event,
                }

    async def start_job(self, request: dict[str, Any]) -> dict[str, Any]:
        """ジョブを登録してバックグラウンド実行し、すぐ job_id を返す。"""
        job_id = str(request.get("job_id") or new_id("job"))
        provider_id = str(request.get("provider_id") or self.config.image.default_provider)
        if self.db.get_job(job_id) is None:
            self.db.insert_job(job_id, "image", provider_id, request)
        payload = dict(request)
        payload["job_id"] = job_id

        async def runner(active_id: str) -> None:
            # キャンセルされていなければ本生成を進める。
            payload["job_id"] = active_id
            await self.generate_now(payload)

        self.jobs.start(job_id, runner)
        return self.db.get_job(job_id) or {"job_id": job_id, "status": "queued"}

    async def cancel_active(self, job_id: str) -> dict[str, Any]:
        """実行中ジョブへキャンセルを伝え、Provider 側も止める。"""
        self.jobs._cancel_flags[job_id] = True
        task = self.jobs._tasks.get(job_id)
        if task and not task.done():
            task.cancel()
        provider = self._active_provider
        stopped = True
        if provider is not None and self._active_job_id == job_id:
            try:
                result = await provider.cancel(job_id)
                # Mock など stopped を返さない Provider は、停止依頼成功を停止済みとみなす。
                if "stopped" in result:
                    stopped = bool(result.get("stopped"))
            except Exception:
                # Provider 側キャンセル失敗でもフラグは残す。
                stopped = False
        if not stopped and self._active_job_id == job_id:
            self.db.update_job(job_id, status="cancelling")
            payload = self.db.get_job(job_id) or {"job_id": job_id}
            payload["status"] = "cancelling"
            payload["stopped"] = False
            return payload
        self.db.update_job(job_id, status="cancelled")
        payload = self.db.get_job(job_id) or {"job_id": job_id, "status": "cancelled"}
        payload["stopped"] = True
        return payload

    def _normalize_model_ref(self, value: Any, suffixes: set[str]) -> str | None:
        """パス指定なら実在確認し、名前指定ならそのまま返す。"""
        text = str(value or "").strip()
        if not text:
            return None
        # パス指定だけ許可ルート内の実ファイルを要求する。
        if looks_like_filesystem_path(text):
            return str(resolve_model_file(text, self.config, suffixes))
        return text

    def get_result(self, result_id: str) -> dict[str, Any] | None:
        row = self.db.query_one(
            "SELECT * FROM generation_results WHERE result_id = ?",
            (result_id,),
        )
        if row is None:
            return None
        row["metadata"] = json.loads(row.pop("metadata_json"))
        return row
