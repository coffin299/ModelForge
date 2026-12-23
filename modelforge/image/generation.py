"""生成ジョブの実行、履歴、結果保存。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from modelforge.character.service import CharacterService
from modelforge.config import AppConfig
from modelforge.db.store import Database, new_id, utc_now
from modelforge.errors import JobError, ProviderError
from modelforge.gpu.manager import GpuResourceManager
from modelforge.gpu.residency import ModelResidencyController
from modelforge.image.jobs import JobScheduler
from modelforge.image.providers.diffusers_provider import DiffusersWorkerProvider
from modelforge.image.router import ProviderRouter
from modelforge.lora.service import LoraService
from modelforge.prompt.composer import PromptComposer
from modelforge.prompt.enhancer import contains_non_english
from modelforge.prompt.schema import validate_prompt_payload
from modelforge.threed.inputs import VIEW_FILE_NAMES, inspect_image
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
        # 後始末中のジョブ。二重キャンセルで finally を中断させない。
        self._cleanup_jobs: set[str] = set()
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
        reference_path = None
        if request.get("use_reference"):
            # 参照を使えないのに、プロンプトだけで生成して成功にしない。
            if not capabilities.get("reference_images"):
                raise ProviderError(
                    "参照画像に似せる生成は使えません。"
                    "ローカル Diffusers と参照用モデル（IP-Adapter）が必要です。"
                )
            reference_path = self._reference_for_view(
                str(request.get("character_id") or "").strip(),
                str(request.get("view_id") or "front"),
            )
            request = {**request, "reference_images": [reference_path]}
        identity_lock = {}
        character_id = str(request.get("character_id") or "").strip()
        if character_id:
            # 存在しないキャラクターでは生成しない。
            self.characters.get(character_id)
            # 強化で英訳した Lock があれば、英語版を使う。
            identity_lock = self.characters.get_english_locks(character_id)
        llm_payload = request.get("llm_payload") or {}
        if llm_payload:
            # 未検証の LLM JSON は Provider へ渡さない。
            validate_prompt_payload(llm_payload)
        user_input = str(request.get("user_input") or "")
        positive_prompt = str(request.get("positive_prompt") or "")
        # LLM JSON が無ければ Positive 欄が正。追加の指示で強化結果を置き換えない。
        if llm_payload:
            base_text = user_input or positive_prompt
        else:
            base_text = positive_prompt or user_input
        composed = self.composer.compose(
            {
                "llm_payload": llm_payload,
                "identity_lock": identity_lock,
                "user_input": base_text,
                "fixed_positive": request.get("fixed_positive", ""),
                "fixed_negative": request.get("fixed_negative", ""),
                "user_negative": request.get("negative_prompt", ""),
                "prompt_format": request.get("prompt_format", "hybrid"),
                "auto_negative": request.get(
                    "auto_negative",
                    self.config.image.auto_negative,
                ),
                "view_id": request.get("view_id", "front"),
                # 複数視点だけが指定する、向きのプロンプト。
                "view_prompt": request.get("view_prompt", ""),
                "view_negative": request.get("view_negative", ""),
                "trigger_words": prepared_loras["trigger_words"],
            }
        )
        # 強化していない日本語などは翻訳されないので、結果の警告で知らせる。
        if contains_non_english(composed["positive_prompt"]):
            composed["warnings"].append(
                "Positive Prompt に英語以外が含まれます。"
                "「プロンプトを強化」を実行すると英語になります。"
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
        # API の BackgroundTasks 経路でもキャンセルが生成タスクへ届くようにする。
        current_task = asyncio.current_task()
        previous_task = self.jobs._tasks.get(job_id)
        if current_task is not None:
            self.jobs._tasks[job_id] = current_task
        cancelled_by_task = False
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
            # img2img 非対応なら init_image / denoise を黙殺しない。
            wants_img2img = bool(request.get("init_image")) or (
                request.get("denoise") is not None
            )
            if wants_img2img and not capabilities.get("img2img"):
                raise ProviderError("img2img を適用できない Provider です。")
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
            applied = (
                bool(image_path)
                and result.get("status") == "completed"
            )
            # 完了して画像が確定したときだけ result_id を発行する。
            result_id = new_id("result") if applied else None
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
                "reference_image": reference_path if applied else None,
            }
            if result.get("image_path") and result_id:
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
            if result_id:
                result["result_id"] = result_id
            result["metadata"] = metadata
        except asyncio.CancelledError:
            # タスク割り込みでも失敗扱いにせず、後始末へ進む。
            cancelled_by_task = True
            self.jobs._cancel_flags[job_id] = True
        except Exception as exc:
            # キャンセル完了は Worker 停止後に確定する。失敗だけ先に記録する。
            if not self.jobs.is_cancelled(job_id):
                self.db.update_job(job_id, status="failed", error_message=str(exc))
            raise
        finally:
            # 二重キャンセルでも finish とロック解放を最後まで走らせる。
            self._cleanup_jobs.add(job_id)
            try:
                eject_event = await asyncio.shield(
                    self._cleanup_after_generate(job_id, provider, owner)
                )
            finally:
                self._cleanup_jobs.discard(job_id)
                # この生成が登録したタスクだけ外す。
                if (
                    current_task is not None
                    and self.jobs._tasks.get(job_id) is current_task
                ):
                    if previous_task is not None and previous_task is not current_task:
                        self.jobs._tasks[job_id] = previous_task
                    else:
                        self.jobs._tasks.pop(job_id, None)
            if result is not None:
                result["residency"] = {
                    "role": "image",
                    "ejected": bool(eject_event and eject_event.get("ejected", True)),
                    "event": eject_event,
                }
        if cancelled_by_task:
            raise ProviderError("画像生成はキャンセルされました。")
        return result

    async def mirror_result(self, source_path: str) -> dict[str, Any]:
        """画像を左右反転し、新しい生成結果として残す。GPU は使わない。"""
        source = Path(source_path)
        # 元画像が消えていれば、反転できないと伝える。
        if not source.is_file():
            raise ProviderError(f"反転する元の画像がありません: {source}")
        job_id = new_id("job")
        destination = self.config.storage.generated / job_id / "result.png"
        # 通常の生成と同じく、ジョブ履歴に残す。
        self.db.insert_job(job_id, "image", "diffusers", {"mirrored_from": str(source)})
        try:
            mirrorer = DiffusersWorkerProvider(self.config.storage.generated)
            await mirrorer.mirror(source, destination)
        except Exception as exc:
            self.db.update_job(job_id, status="failed", error_message=str(exc))
            raise
        metadata = {
            "provider_id": "diffusers",
            "mirrored_from": str(source),
            # 反転で作ったことを、結果にも残す。
            "warnings": ["左右反転で作った画像です。左右非対称の装飾は逆になります。"],
        }
        result_id = new_id("result")
        self.db.execute(
            """
            INSERT INTO generation_results (
                result_id, job_id, image_path, metadata_json, approved, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                result_id,
                job_id,
                str(destination),
                json.dumps(metadata, ensure_ascii=False),
                None,
                utc_now(),
            ),
        )
        self.db.update_job(job_id, status="completed", progress=1.0)
        # 通常の生成結果と同じ形で返す。
        return {
            "job_id": job_id,
            "status": "completed",
            "image_path": str(destination),
            "result_id": result_id,
            "metadata": metadata,
        }

    def _reference_for_view(self, character_id: str, view_id: str) -> str:
        """その方向の承認済み参照を返す。無ければ正面の参照を使う。"""
        approved = [
            item
            for item in (
                self.characters.list_references(character_id) if character_id else []
            )
            if item.get("approved")
        ]
        # left と left_side のような別名は、同じ方向として扱う。
        for file_name in (VIEW_FILE_NAMES.get(view_id), VIEW_FILE_NAMES["front"]):
            for item in approved:
                if VIEW_FILE_NAMES.get(str(item.get("view_id"))) == file_name:
                    return str(item["image_path"])
        raise ProviderError("参照画像がありません。正面の枠に画像を置いてください。")

    async def _cleanup_after_generate(
        self,
        job_id: str,
        provider: Any,
        owner: str | None,
    ) -> dict[str, Any] | None:
        """Worker 停止を待ってから eject し、GPU ロックを返す。"""
        # Worker が死ぬ前にロックを返すと、次モデルと二重常駐し得る。
        workers_stopped = await asyncio.to_thread(wait_for_workers)
        finish_token = owner or self.residency._owner_token
        eject_event = None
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
            current = self.db.get_job(job_id) or {}
            # 完了済み結果をキャンセルで塗り替えない。
            if current.get("status") not in {"completed", "failed"}:
                # 止まっていないのに cancelled と申告しない。
                self.db.update_job(
                    job_id,
                    status="cancelled" if workers_stopped else "cancelling",
                )
        if not workers_stopped:
            raise ProviderError("Worker が停止していないため GPU ロックを解放しません。")
        return eject_event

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
        job = self.db.get_job(job_id)
        # 存在しないジョブを cancelled として作らない。
        if job is None:
            raise JobError(f"ジョブが見つかりません: {job_id}")
        # 完了済み・失敗済み・確定キャンセルは状態を上書きしない。
        if job["status"] in {"completed", "failed", "cancelled"}:
            payload = dict(job)
            payload["stopped"] = True
            return payload
        already_cancelling = self.jobs.is_cancelled(job_id) or job["status"] == "cancelling"
        self.jobs._cancel_flags[job_id] = True
        task = self.jobs._tasks.get(job_id)
        # 初回だけ生成タスクへ割り込み、後始末中の再 cancel はしない。
        if (
            not already_cancelling
            and job_id not in self._cleanup_jobs
            and task
            and not task.done()
        ):
            task.cancel()
        provider = self._active_provider
        stopped = True
        if provider is not None and self._active_job_id == job_id:
            try:
                result = await provider.cancel(job_id)
                # stopped を返さない Provider は、停止依頼成功を停止済みとみなす。
                if "stopped" in result:
                    stopped = bool(result.get("stopped"))
            except Exception:
                # Provider 側キャンセル失敗でもフラグは残す。
                stopped = False
        if job_id in self._cleanup_jobs or (not stopped and self._active_job_id == job_id):
            current = self.db.get_job(job_id) or job
            # 後始末中は cancelled と確定しない。
            if current.get("status") not in {"completed", "failed", "cancelled"}:
                self.db.update_job(job_id, status="cancelling")
            payload = self.db.get_job(job_id) or {"job_id": job_id}
            payload["status"] = payload.get("status") or "cancelling"
            payload["stopped"] = False if payload.get("status") == "cancelling" else True
            return payload
        current = self.db.get_job(job_id) or job
        if current.get("status") not in {"completed", "failed"}:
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
