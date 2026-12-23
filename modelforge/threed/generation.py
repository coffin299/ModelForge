"""3D 生成ジョブ、レビュー、再試行。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from modelforge.character.service import CharacterService
from modelforge.config import AppConfig
from modelforge.db.store import Database, new_id, utc_now
from modelforge.errors import JobError, ProviderError, ThreeDError
from modelforge.gpu.manager import GpuResourceManager
from modelforge.gpu.residency import ModelResidencyController
from modelforge.registry import get_model, load_registry
from modelforge.threed.artifacts import ArtifactStore
from modelforge.threed.export import MeshExporter
from modelforge.threed.inputs import ThreeDInputProcessor
from modelforge.threed.meshutil import inspect_mesh
from modelforge.storage import safe_storage_id
from modelforge.threed.providers.worker import wait_for_workers
from modelforge.threed.router import ThreeDProviderRouter

# 指示書の状態遷移。DB には小文字で保存する。
JOB_STATES = (
    "pending",
    "preprocessing",
    "queued",
    "generating",
    "validating",
    "completed",
    "failed",
    "cancelled",
    "cancelling",
)


class ThreeDGenerationManager:
    """入力処理から Artifact 登録までを管理する。"""

    def __init__(
        self,
        config: AppConfig,
        db: Database,
        gpu: GpuResourceManager,
        characters: CharacterService,
        residency: ModelResidencyController | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self.gpu = gpu
        self.characters = characters
        self.router = ThreeDProviderRouter(config)
        self.inputs = ThreeDInputProcessor(config, characters)
        self.artifacts = ArtifactStore(db)
        self.exporter = MeshExporter(config)
        self._cancel_flags: dict[str, bool] = {}
        self._active_provider = None
        self._active_job_id = None
        # 後始末中のジョブ。二重キャンセルで finally を中断させない。
        self._cleanup_jobs: set[str] = set()
        # 実行中 3D タスク。キャンセルの冪等化に使う。
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        # 共有されていなければ、この Manager 専用の常駐制御を作る。
        self.residency = residency or ModelResidencyController(
            gpu,
            eject_after_use=config.image.eject_after_use,
            settle_ms=config.image.vram_settle_ms,
        )

    def create_job(self, request: dict[str, Any]) -> dict[str, Any]:
        """ジョブを pending で登録する。"""
        job_id = new_id("tdjob")
        now = utc_now()
        provider_id = str(
            request.get("provider_id") or self.config.threed.default_provider
        )
        if request.get("model_id"):
            model_id = str(request["model_id"])
        elif provider_id == "mock":
            model_id = "mock-3d"
        elif provider_id == "stable-fast-3d":
            model_id = "stable-fast-3d"
        else:
            model_id = self.config.threed.default_model
        license_json = self._license_metadata(model_id)
        self.db.execute(
            """
            INSERT INTO threed_jobs (
                job_id, character_id, provider_id, model_id, reference_set_id,
                status, progress, input_json, params_json, output_artifact_ids_json,
                model_revision, license_json, review_status, error_message,
                started_at, completed_at, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                request.get("character_id"),
                provider_id,
                model_id,
                request.get("reference_set_id"),
                "pending",
                0.0,
                json.dumps(request, ensure_ascii=False),
                json.dumps(request.get("params") or {}, ensure_ascii=False),
                "[]",
                license_json.get("revision"),
                json.dumps(license_json, ensure_ascii=False),
                "pending",
                None,
                None,
                None,
                now,
                now,
            ),
        )
        self._cancel_flags[job_id] = False
        return self.get_job(job_id)

    async def generate_now(self, request: dict[str, Any]) -> dict[str, Any]:
        """テストと UI 向けにジョブを最後まで進める。"""
        job = self.create_job(request)
        return await self.run_job(job["job_id"])

    async def run_job(self, job_id: str) -> dict[str, Any]:
        """前処理から検証まで順に実行する。"""
        job = self.get_job(job_id)
        request = json.loads(job["input_json"])
        self._update(job_id, status="preprocessing", progress=0.1, started=True)
        workers_stopped = True
        # 3D 実行タスクを覚え、二重キャンセルでも後始末を守る。
        current_task = asyncio.current_task()
        previous_task = self._tasks.get(job_id)
        if current_task is not None:
            self._tasks[job_id] = current_task
        try:
            prepared = self._prepare_inputs(job, request)
            self._raise_if_cancelled(job_id)
            if not await asyncio.to_thread(wait_for_workers):
                raise ProviderError("旧 Worker が停止していないため、次のモデルを載せません。")
            self._update(job_id, status="queued", progress=0.25)
            provider = self.router.create(job["provider_id"])
            # 後続の eject が同じ 3D Provider を外せるように記録する。
            previous_id = self.residency.last_provider_ids.get("threed")
            if previous_id:
                self.residency.last_provider_ids["threed:previous"] = previous_id
            self.residency.last_provider_ids["threed"] = job["provider_id"]
            required_mb = None
            license_info = job.get("license") or {}
            # Mock は GPU を使わないので VRAM 要件を課さない。
            if job["provider_id"] != "mock" and license_info.get("vram_gb"):
                required_mb = int(float(license_info["vram_gb"]) * 1024)
            # 画像や LLM が残っていれば先に eject する。
            await self.residency.prepare(
                "threed",
                required_mb=required_mb or self.config.image.required_free_mb,
                eject_after_use=request.get("eject_after_use"),
            )
            owner = None
            eject_event = None
            workers_stopped = True
            self._active_provider = provider
            self._active_job_id = job_id
            try:
                owner = self.gpu.acquire("threed")
                self.residency.bind_owner(owner)
                self._update(job_id, status="generating", progress=0.4)
                output_dir = self._output_dir(job)
                views = prepared.get("provider_views") or {}
                resident = self.residency._residents.get("threed")
                # 同役割の旧 Provider はロード前に外す。
                if resident is not None and resident is not provider:
                    await self.residency.adopt("threed", provider)
                # Worker 型は generate 内で別プロセスとしてモデルを載せる。
                await provider.load_model(
                    {"model_id": job.get("model_id"), "job_id": job_id}
                )
                await self.residency.adopt("threed", provider)
                # status 確認後でも、生成開始前にキャンセルを再確認する。
                self._raise_if_cancelled(job_id)
                result = await provider.generate(
                    {
                        "job_id": job_id,
                        "output_dir": str(output_dir),
                        "views": views,
                        "params": request.get("params") or {},
                    }
                )
                # Worker 終了前に使用量ピークを残す。既に落ちていても直前値を使う。
                self.residency.note_usage("threed")
            finally:
                # 二重キャンセルでも finish とロック解放を最後まで走らせる。
                self._cleanup_jobs.add(job_id)
                try:
                    eject_event, workers_stopped = await asyncio.shield(
                        self._cleanup_after_generate(job_id, provider, owner)
                    )
                finally:
                    self._cleanup_jobs.discard(job_id)
            self._raise_if_cancelled(job_id)
            self._update(job_id, status="validating", progress=0.8)
            artifact_ids = self._register_outputs(job, result, output_dir)
            self._update(
                job_id,
                status="completed",
                progress=1.0,
                completed=True,
                artifact_ids=artifact_ids,
            )
            payload = self.get_job(job_id)
            payload["prepared"] = prepared
            payload["result"] = result
            payload["artifacts"] = [self.artifacts.get(item) for item in artifact_ids]
            payload["residency"] = {
                "role": "threed",
                "ejected": bool(eject_event and eject_event.get("ejected", True)),
                "event": eject_event,
            }
            return payload
        except asyncio.CancelledError:
            # タスク割り込みでも失敗扱いにせず、キャンセルとして残す。
            self._cancel_flags[job_id] = True
            status = "cancelled" if workers_stopped else "cancelling"
            current = self.get_job(job_id)
            if current.get("status") not in {"completed", "failed", "cancelled"}:
                self._update(
                    job_id,
                    status=status,
                    error_message="3D 生成はキャンセルされました。",
                    completed=workers_stopped,
                )
            raise
        except Exception as exc:
            if self._cancel_flags.get(job_id):
                # Worker が残っている間は cancelled と確定しない。
                status = "cancelled" if workers_stopped else "cancelling"
                current = self.get_job(job_id)
                if current.get("status") not in {"completed", "failed"}:
                    self._update(
                        job_id,
                        status=status,
                        error_message=str(exc),
                        completed=workers_stopped,
                    )
            else:
                current = self.get_job(job_id)
                if current.get("status") not in {"completed", "cancelled"}:
                    self._update(
                        job_id,
                        status="failed",
                        error_message=str(exc),
                        completed=True,
                    )
            raise
        finally:
            # この実行が登録したタスクだけ外す。
            if current_task is not None and self._tasks.get(job_id) is current_task:
                if previous_task is not None and previous_task is not current_task:
                    self._tasks[job_id] = previous_task
                else:
                    self._tasks.pop(job_id, None)

    async def _cleanup_after_generate(
        self,
        job_id: str,
        provider: Any,
        owner: str | None,
    ) -> tuple[dict[str, Any] | None, bool]:
        """Worker 停止を待ってから eject し、GPU ロックを返す。"""
        # Worker 死亡前にロックを返さない。
        workers_stopped = await asyncio.to_thread(wait_for_workers)
        finish_token = owner or self.residency._owner_token
        eject_event = None
        # Worker 終了後に常駐記録を外し、次モデル用に VRAM を空ける。
        try:
            if not workers_stopped:
                self.residency._halt(
                    "Worker が停止していないため Scheduler を止めます。"
                )
            eject_event = await self.residency.finish(
                "threed",
                provider,
                owner_token=finish_token,
            )
        finally:
            if owner and workers_stopped:
                self.gpu.release("threed", owner)
            self._active_provider = None
            self._active_job_id = None
        if not workers_stopped:
            raise ProviderError(
                "Worker が停止していないため GPU ロックを解放しません。"
            )
        return eject_event, workers_stopped

    def retry(self, job_id: str) -> dict[str, Any]:
        """元の入力とパラメータで新しいジョブを作る。"""
        job = self.get_job(job_id)
        request = json.loads(job["input_json"])
        request["retry_of"] = job_id
        return self.create_job(request)

    def cancel(self, job_id: str) -> dict[str, Any]:
        job = self.get_job(job_id)
        if job["status"] in {"completed", "failed", "cancelled"}:
            return job
        self._cancel_flags[job_id] = True
        # 実行中は stopped 確認まで cancelled と確定しない。
        if self._active_job_id == job_id:
            self._update(job_id, status="cancelling")
            return self.get_job(job_id)
        self._update(job_id, status="cancelled", completed=True)
        return self.get_job(job_id)

    async def cancel_active(self, job_id: str) -> dict[str, Any]:
        """キャンセルフラグを立て、実行中 Provider にも停止を依頼する。"""
        cancelled = self.cancel(job_id)
        # 完了済みなら Provider 停止も状態更新もしない。
        if cancelled.get("status") in {"completed", "failed", "cancelled"} and job_id not in self._cleanup_jobs:
            cancelled["stopped"] = True
            return cancelled
        provider = self._active_provider
        stopped = False
        if provider is not None and self._active_job_id == job_id:
            try:
                result = await provider.cancel(job_id)
                stopped = bool(result.get("stopped"))
            except Exception:
                # Worker が途中停止できなくても eject 経路は finally で走る。
                stopped = False
            # 止まっていないのに cancelled と申告しない。
            if not stopped and self._active_job_id == job_id:
                payload = self.get_job(job_id)
                payload["status"] = "cancelling"
                payload["stopped"] = False
                return payload
            self._update(job_id, status="cancelled", completed=True)
            payload = self.get_job(job_id)
            payload["stopped"] = True
            return payload
        cancelled["stopped"] = True
        return cancelled

    def review(self, job_id: str, action: str) -> dict[str, Any]:
        """自動評価だけで完成扱いにしない。"""
        if action not in {"approve", "reject"}:
            raise ThreeDError("review action は approve か reject です。")
        job = self.get_job(job_id)
        if job["status"] != "completed":
            raise ThreeDError("完了したジョブだけレビューできます。")
        self.db.execute(
            """
            UPDATE threed_jobs
            SET review_status = ?, updated_at = ?
            WHERE job_id = ?
            """,
            (action + "d" if action == "approve" else "rejected", utc_now(), job_id),
        )
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> dict[str, Any]:
        row = self.db.query_one(
            "SELECT * FROM threed_jobs WHERE job_id = ?",
            (job_id,),
        )
        if row is None:
            raise JobError(f"3D ジョブが見つかりません: {job_id}")
        row["output_artifact_ids"] = json.loads(row.pop("output_artifact_ids_json"))
        row["license"] = json.loads(row.pop("license_json") or "{}")
        return row

    def list_jobs(self, character_id: str | None = None) -> list[dict[str, Any]]:
        if character_id:
            rows = self.db.query(
                "SELECT * FROM threed_jobs WHERE character_id = ? ORDER BY created_at",
                (character_id,),
            )
        else:
            rows = self.db.query("SELECT * FROM threed_jobs ORDER BY created_at")
        for row in rows:
            row["output_artifact_ids"] = json.loads(row.pop("output_artifact_ids_json"))
            row["license"] = json.loads(row.pop("license_json") or "{}")
        return rows

    def export_artifact(
        self,
        artifact_id: str,
        export_format: str,
        settings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        artifact = self.artifacts.get(artifact_id)
        source = Path(artifact["file_path"])
        suffix = str(export_format or "").lower().lstrip(".")
        if suffix not in {"fbx", "glb", "gltf", "obj"}:
            raise ThreeDError(f"未対応の Export 形式です: {export_format}")
        export_format = suffix
        version = self.artifacts.next_version(
            artifact.get("character_id"),
            export_format,
        )
        output_dir = source.parent / f"export_{export_format}_v{version:03d}"
        textures = [
            Path(item)
            for item in (artifact.get("metadata") or {}).get("textures") or []
        ]
        manifest = self.exporter.export_package(
            source,
            output_dir,
            export_format,
            settings=settings,
            texture_paths=textures,
        )
        exported = self.artifacts.register(
            file_path=Path(manifest["output"]),
            artifact_type=export_format,
            character_id=artifact.get("character_id"),
            generation_job_id=artifact.get("generation_job_id"),
            source_artifact_id=artifact_id,
            metadata={"origin": "export", "manifest": manifest},
            version=version,
        )
        return {"artifact": exported, "manifest": manifest}

    def _prepare_inputs(
        self,
        job: dict[str, Any],
        request: dict[str, Any],
    ) -> dict[str, Any]:
        character_id = job.get("character_id")
        if request.get("views"):
            prepared = self.inputs.prepare(
                dict(request["views"]),
                character_id,
                job["job_id"],
            )
        elif character_id:
            prepared = self.inputs.extract_from_character(character_id, job["job_id"])
        else:
            raise ThreeDError("Character か views が必要です。")
        provider_id = job["provider_id"]
        # 破損や同一画像の使い回しは Provider 起動前に止める。
        inspected = prepared.get("inspected") or {}
        broken = [name for name, info in inspected.items() if not info.get("ok")]
        if broken:
            raise ThreeDError("入力画像が壊れています: " + ", ".join(broken))
        if prepared.get("duplicates"):
            raise ThreeDError(
                "方向間で同一画像が使われています: "
                + ", ".join(prepared["duplicates"])
            )
        if provider_id == "stable-fast-3d":
            front = (prepared.get("views") or {}).get("front")
            if not front:
                raise ThreeDError("Stable Fast 3D には Front 画像が必要です。")
            prepared["provider_views"] = {"front": front["processed"]}
        elif provider_id == "hunyuan3d-2mv":
            mapped = self.inputs.hunyuan_views(prepared)
            if "front" not in mapped:
                raise ThreeDError("Hunyuan3D-2mv には Front 画像が必要です。")
            if prepared.get("missing"):
                raise ThreeDError(
                    "必須ビューが不足しています: " + ", ".join(prepared["missing"])
                )
            prepared["provider_views"] = mapped
        else:
            if not prepared.get("ok"):
                missing = prepared.get("missing") or []
                raise ThreeDError(
                    "3D 入力が不足または不正です: "
                    + (", ".join(missing) if missing else "validation failed")
                )
            prepared["provider_views"] = {
                key: item["processed"]
                for key, item in (prepared.get("views") or {}).items()
            }
        if request.get("require_complete_views") and prepared.get("missing"):
            raise ThreeDError(
                "必須ビューが不足しています: " + ", ".join(prepared["missing"])
            )
        return prepared

    def _register_outputs(
        self,
        job: dict[str, Any],
        result: dict[str, Any],
        output_dir: Path,
    ) -> list[str]:
        mesh_path = Path(result.get("mesh_path") or "")
        if not mesh_path.is_file():
            raise ThreeDError("生成メッシュが保存されていません。")
        stats = inspect_mesh(mesh_path)
        if not stats.get("has_mesh"):
            raise ThreeDError("生成結果にメッシュがありません。")
        ids = []
        glb = self.artifacts.register(
            file_path=mesh_path,
            artifact_type="glb",
            character_id=job.get("character_id"),
            generation_job_id=job["job_id"],
            source_artifact_id=None,
            metadata={
                "provider": job["provider_id"],
                "model_revision": job.get("model_revision"),
                "license": job.get("license"),
                "stats": stats,
                "origin": "generation",
                "textures": result.get("textures") or [],
            },
        )
        ids.append(glb["artifact_id"])
        fbx_path = Path(result.get("fbx_path") or "")
        if fbx_path.is_file():
            fbx = self.artifacts.register(
                file_path=fbx_path,
                artifact_type="fbx",
                character_id=job.get("character_id"),
                generation_job_id=job["job_id"],
                source_artifact_id=glb["artifact_id"],
                metadata={
                    "provider": job["provider_id"],
                    "origin": "generation",
                    "stats": inspect_mesh(fbx_path),
                },
            )
            ids.append(fbx["artifact_id"])
        elif mesh_path.suffix.lower() != ".fbx":
            try:
                exported = self.export_artifact(glb["artifact_id"], "fbx")
                ids.append(exported["artifact"]["artifact_id"])
            except (ThreeDError, ProviderError) as exc:
                result.setdefault("warnings", []).append(str(exc))
        return ids

    def _output_dir(self, job: dict[str, Any]) -> Path:
        version = 1
        character_id = safe_storage_id(job.get("character_id"), "character_id")
        if character_id:
            root = (
                self.config.storage.characters
                / character_id
                / "3d"
                / "generated"
            )
            existing = sorted(root.glob("v*")) if root.is_dir() else []
            numbers = []
            for item in existing:
                suffix = item.name[1:]
                # v001 形式だけを版番号として数える。
                if suffix.isdigit():
                    numbers.append(int(suffix))
            version = (max(numbers) if numbers else 0) + 1
            path = root / f"v{version:03d}"
        else:
            path = self.config.storage.generated / "threed" / job["job_id"] / "v001"
        # 既存版を上書きしない。
        path.mkdir(parents=True, exist_ok=False)
        return path

    def _license_metadata(self, model_id: str) -> dict[str, Any]:
        try:
            model = get_model(load_registry(self.config.registry_path), model_id)
        except Exception:
            return {
                "model_id": model_id,
                "license": "unknown",
                "revision": None,
            }
        return {
            "model_id": model.id,
            "name": model.license.name,
            "identifier": model.license.identifier,
            "url": model.license.url,
            "commercial_use": model.license.commercial_use,
            "revision": model.source.get("revision"),
            "vram_gb": (model.requirements or {}).get("vram_gb"),
        }

    def _update(
        self,
        job_id: str,
        *,
        status: str | None = None,
        progress: float | None = None,
        error_message: str | None = None,
        artifact_ids: list[str] | None = None,
        started: bool = False,
        completed: bool = False,
    ) -> None:
        current = self.get_job(job_id)
        self.db.execute(
            """
            UPDATE threed_jobs
            SET status = ?, progress = ?, error_message = ?,
                output_artifact_ids_json = ?, started_at = ?, completed_at = ?,
                updated_at = ?
            WHERE job_id = ?
            """,
            (
                status or current["status"],
                current["progress"] if progress is None else progress,
                current["error_message"] if error_message is None else error_message,
                json.dumps(
                    artifact_ids
                    if artifact_ids is not None
                    else current["output_artifact_ids"]
                ),
                utc_now() if started else current.get("started_at"),
                utc_now() if completed else current.get("completed_at"),
                utc_now(),
                job_id,
            ),
        )

    def _raise_if_cancelled(self, job_id: str) -> None:
        if self._cancel_flags.get(job_id):
            raise JobError("3D ジョブはキャンセルされました。")
