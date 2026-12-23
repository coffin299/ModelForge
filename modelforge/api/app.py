"""FastAPI アプリケーション。"""

from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import os
import secrets
import socket
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from modelforge.character.service import CharacterService
from modelforge.config import load_config
from modelforge.db.store import Database, new_id, utc_now
from modelforge.download.manager import download_model
from modelforge.errors import ModelForgeError
from modelforge.license_gate import DownloadConsent, ensure_download_allowed
from modelforge.registry import get_model, load_registry
from modelforge.engines.install_control import request_install_cancel
from modelforge.engines.setup import (
    engine_status,
    reserve_install,
    run_reserved_install,
)
from modelforge.env_settings import current_api_token, public_env_status, save_env_settings
from modelforge.setup_state import load_setup, registry_payload, save_setup
from modelforge.gpu.manager import GpuResourceManager
from modelforge.gpu.residency import ModelResidencyController
from modelforge.image.assets import AssetService
from modelforge.image.generation import GenerationManager
from modelforge.image.router import ProviderRouter
from modelforge.image.scan import scan_models
from modelforge.lora.service import LoraService
from modelforge.multiview.service import MultiViewService
from modelforge.prompt.composer import PromptComposer
from modelforge.prompt.enhancer import PromptEnhancer
from modelforge.prompt.providers.llamacpp import LlamaCppPromptProvider
from modelforge.prompt.system_prompt import SystemPromptManager
from modelforge.blender.service import BlenderService
from modelforge.storage import ensure_storage_dirs
from modelforge.ui_prefs import load_ui_prefs, save_ui_prefs
from modelforge.threed.generation import ThreeDGenerationManager
from modelforge.threed.inputs import VIEW_FILE_NAMES
from modelforge.training.caption import CaptionGenerator
from modelforge.training.dataset import DatasetBuilder
from modelforge.training.evaluator import TrainingEvaluator
from modelforge.training.manager import TrainingManager


class ProviderRegisterRequest(BaseModel):
    provider_id: str
    provider_type: str
    base_url: str | None = None


class ScanRequest(BaseModel):
    directories: list[str] = Field(default_factory=list)
    compute_hash: bool = False


class EnhanceRequest(BaseModel):
    user_input: str
    mode: str = "balanced"
    prompt_format: str = "hybrid"
    character_id: str | None = None
    auto_negative: bool | None = None
    fixed_positive: str = ""
    fixed_negative: str = ""
    eject_after_use: bool | None = None


class GenerateRequest(BaseModel):
    provider_id: str | None = None
    checkpoint: str | None = None
    vae: str | None = None
    positive_prompt: str = ""
    negative_prompt: str = ""
    user_input: str = ""
    width: int = 512
    height: int = 512
    steps: int = 20
    cfg: float = 7
    seed: int = 1
    sampler: str = "euler"
    lora_stack: list[dict[str, Any]] = Field(default_factory=list)
    character_id: str | None = None
    prompt_format: str = "hybrid"
    fixed_positive: str = ""
    fixed_negative: str = ""
    llm_payload: dict[str, Any] = Field(default_factory=dict)
    eject_after_use: bool | None = None
    init_image: str | None = None
    denoise: float | None = None
    # キャラクターの承認済み参照に似せて生成する。
    use_reference: bool = False
    reference_scale: float = Field(0.5, ge=0, le=1)
    # 複数視点の右側面を、左側面の左右反転で作る。
    mirror_side: bool = False


class CharacterCreateRequest(BaseModel):
    name: str
    profile: dict[str, Any] = Field(default_factory=dict)


class IdentityLockRequest(BaseModel):
    locks: dict[str, Any]


class ReferenceRequest(BaseModel):
    image_path: str
    view_id: str | None = None
    approved: bool = False
    # 同じ方向の以前の承認を外して、この画像に入れ替える。
    replace: bool = False


class AssetExcludeRequest(BaseModel):
    # false なら除外した画像を一覧へ戻す。
    excluded: bool = True


class LoraRegisterRequest(BaseModel):
    file_path: str
    name: str | None = None
    trigger_words: list[str] = Field(default_factory=list)
    weight: float = 1.0


class DatasetRequest(BaseModel):
    image_paths: list[str]
    character_id: str | None = None
    captions: dict[str, str] = Field(default_factory=dict)


class UiPrefsRequest(BaseModel):
    checkpoint_path: str | None = None
    vae_path: str | None = None
    llm_model_path: str | None = None


class TrainRequest(BaseModel):
    dataset_id: str
    params: dict[str, Any] = Field(default_factory=dict)


class MultiViewCreateRequest(BaseModel):
    character_id: str | None = None
    generate: dict[str, Any] = Field(default_factory=dict)


class ThreeDJobRequest(BaseModel):
    character_id: str | None = None
    provider_id: str | None = None
    model_id: str | None = None
    views: dict[str, str] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)
    require_complete_views: bool = False
    eject_after_use: bool | None = None


class ThreeDReviewRequest(BaseModel):
    action: str


class ThreeDExportRequest(BaseModel):
    artifact_id: str
    format: str = "fbx"
    settings: dict[str, Any] = Field(default_factory=dict)


class BlenderPathRequest(BaseModel):
    executable: str


class BlenderOpenRequest(BaseModel):
    artifact_id: str
    gui: bool = True


class BlenderImportRequest(BaseModel):
    file_path: str
    character_id: str | None = None
    source_artifact_id: str | None = None
    generation_job_id: str | None = None


class ModelDownloadRequest(BaseModel):
    accept_license: bool = False
    allow_disabled: bool = False
    variant: str | None = None
    force: bool = False


class SetupCompleteRequest(BaseModel):
    skipped_download: bool = False


class EnvSettingsRequest(BaseModel):
    values: dict[str, str] = Field(default_factory=dict)
    clear: list[str] = Field(default_factory=list)


class EngineInstallRequest(BaseModel):
    consent: bool = False
    llama: bool = True
    diffusers: bool = True
    # 3D はライセンスが別なので、指定したときだけ導入する。
    hunyuan: bool = False


def create_app() -> FastAPI:
    """設定を読み、API と UI を組み立てる。"""
    config = load_config()
    ensure_storage_dirs(config)
    db = Database(config.image.db_path)
    gpu = GpuResourceManager(
        mode=config.image.gpu_mode,
        allow_unknown=config.image.allow_unknown_vram,
    )
    residency = ModelResidencyController(
        gpu,
        eject_after_use=config.image.eject_after_use,
        settle_ms=config.image.vram_settle_ms,
        required_free_mb={
            "image": config.image.required_free_mb,
            "llm": config.image.llm_required_free_mb,
            "threed": config.image.required_free_mb,
            "training": config.image.required_free_mb,
        },
    )
    characters = CharacterService(db, config)
    assets = AssetService(db, config, characters)
    loras = LoraService(db, config)
    generation = GenerationManager(config, db, gpu, characters, loras, residency)
    multiview = MultiViewService(db, generation, characters)
    datasets = DatasetBuilder(db, config)
    training = TrainingManager(db, config, gpu, loras)
    router = ProviderRouter(config)
    threed = ThreeDGenerationManager(config, db, gpu, characters, residency)
    blender = BlenderService(config, db, threed.artifacts)
    app = FastAPI(title="ModelForge", version="0.4.1")
    # GUI からの env 更新を、HTML を読める同一オリジン操作に限る。
    env_csrf = secrets.token_urlsafe(32)

    def _host_name(request: Request) -> str:
        """Host ヘッダからポートを除いた名前を返す。"""
        host = (request.headers.get("host") or "").strip().lower()
        # IPv6 の角括弧付き Host に対応する。
        if host.startswith("["):
            end = host.find("]")
            return host[1:end] if end > 0 else host
        return host.split(":")[0]

    def _host_allowed(name: str) -> bool:
        """待ち受け設定に応じて Host を許可する。DNS リバインディング名は拒否する。"""
        return name in _allowed_request_hosts()

    def _token_matches(request: Request, token: str) -> bool:
        """Bearer か専用ヘッダが現在の API トークンと一致するか。"""
        header = request.headers.get("authorization", "")
        alt = request.headers.get("x-modelforge-token", "")
        expected = f"Bearer {token}"
        header_ok = len(header) == len(expected) and hmac.compare_digest(header, expected)
        alt_ok = len(alt) == len(token) and hmac.compare_digest(alt, token)
        return header_ok or alt_ok

    def _env_csrf_ok(request: Request) -> bool:
        """画面へ埋め込んだ CSRF 値が一致するか。"""
        got = request.headers.get("x-modelforge-env-csrf", "")
        return bool(got) and len(got) == len(env_csrf) and hmac.compare_digest(got, env_csrf)

    @app.middleware("http")
    async def require_api_token(request, call_next):
        # トークン設定時だけ API を保護する。UI 静的ファイルは通す。
        path = request.url.path
        protected = path.startswith("/api/") or path in {"/docs", "/openapi.json", "/redoc"}
        # DNS リバインディングで別 Host から API を叩かせない。
        if protected and not _host_allowed(_host_name(request)):
            return JSONResponse(status_code=400, content={"detail": "許可されていない Host です。"})
        api_token = current_api_token()
        if api_token and protected:
            if not _token_matches(request, api_token):
                return JSONResponse(status_code=401, content={"detail": "認証が必要です。"})
        return await call_next(request)
    download_jobs: dict[str, dict[str, Any]] = {}
    web_dir = Path(__file__).resolve().parents[1] / "web"
    if web_dir.is_dir():
        app.mount("/static", StaticFiles(directory=web_dir), name="static")

    def llm_provider():
        """現在の設定と保存済みパスから、llama.cpp の Provider を作る。"""
        prefs = load_ui_prefs(config)
        # 保存済みパスがあれば設定ファイルより優先する。
        model_path = prefs.get("llm_model_path") or config.image.llm_model_path
        model_name = config.image.llm_model_name
        if model_path:
            # ファイル名からモデル名を取り、サーバ側の識別に使う。
            model_name = Path(model_path).stem or model_name
        live_url = os.environ.get("MODELFORGE_LLM_BASE_URL", "").strip()
        return LlamaCppPromptProvider(
            live_url or config.image.llm_base_url,
            model_name,
            timeout_seconds=config.image.llm_timeout_seconds,
            model_path=model_path,
        )

    # 記録が無くても、既定バックエンドへ unload を依頼できるようにする。
    residency.register_backend("llm", llm_provider)
    residency.register_backend(
        "image",
        lambda: router.create(
            residency.last_provider_ids.get("image") or config.image.default_provider
        ),
    )
    residency.register_backend(
        "threed",
        lambda: threed.router.create(
            residency.last_provider_ids.get("threed") or config.threed.default_provider
        ),
    )

    @app.exception_handler(ModelForgeError)
    async def handle_app_error(_, exc: ModelForgeError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.get("/")
    async def index():
        index_path = web_dir / "index.html"
        if not index_path.is_file():
            return {"name": "ModelForge", "ui": False}
        html = index_path.read_text(encoding="utf-8")
        # CSRF 値は HTML にだけ埋め、API 応答へは出さない。
        html = html.replace(
            '<meta charset="UTF-8">',
            '<meta charset="UTF-8">\n  <meta name="modelforge-env-csrf" content="'
            + env_csrf
            + '">',
            1,
        )
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    @app.get("/api/image/providers")
    async def list_providers():
        items = []
        for provider_id in router.list_provider_ids():
            provider = router.create(provider_id)
            items.append(
                {
                    "provider_id": provider_id,
                    "status": await provider.get_status(),
                    "capabilities": await provider.get_capabilities(),
                }
            )
        return {"providers": items}

    @app.post("/api/image/providers")
    async def register_provider(body: ProviderRegisterRequest):
        db.execute(
            """
            INSERT OR REPLACE INTO generation_providers (
                provider_id, provider_type, base_url, enabled,
                capabilities_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                body.provider_id,
                body.provider_type,
                body.base_url,
                1,
                "{}",
                utc_now(),
                utc_now(),
            ),
        )
        return {"provider_id": body.provider_id, "registered": True}

    @app.get("/api/image/providers/{provider_id}/status")
    async def provider_status(provider_id: str):
        provider = router.create(provider_id)
        return await provider.get_status()

    @app.get("/api/image/providers/{provider_id}/models")
    async def provider_models(provider_id: str):
        provider = router.create(provider_id)
        try:
            models = await provider.list_models()
        except ModelForgeError as exc:
            return {"models": [], "detail": str(exc)}
        return {"models": models}

    @app.get("/api/image/models")
    async def list_models():
        return {"models": db.query("SELECT * FROM generation_models")}

    @app.post("/api/image/models/scan")
    async def scan_generation_models(body: ScanRequest):
        from modelforge.storage import resolve_scan_path

        if body.directories:
            roots = [resolve_scan_path(item, config) for item in body.directories]
        else:
            roots = [config.storage.models, config.storage.loras, config.storage.llm]
        found = scan_models(roots, compute_hash=body.compute_hash)
        for item in found:
            db.execute(
                """
                INSERT OR REPLACE INTO generation_models (
                    model_id, name, model_type, architecture, file_path, file_size,
                    sha256, base_model, provider_compatibility_json, metadata_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item["model_id"],
                    item["name"],
                    item["model_type"],
                    item["architecture"],
                    item["file_path"],
                    item["file_size"],
                    item["sha256"],
                    item["base_model"],
                    json.dumps(item["provider_compatibility"]),
                    item["metadata_status"],
                ),
            )
        return {"models": found}

    @app.post("/api/image/generate")
    async def generate_image(body: GenerateRequest):
        return await generation.generate_now(body.model_dump())

    @app.post("/api/image/jobs")
    async def start_image_job(body: GenerateRequest, background_tasks: BackgroundTasks):
        # すぐ job_id を返し、生成中にキャンセルできるようにする。
        payload = body.model_dump()
        job_id = str(payload.get("job_id") or new_id("job"))
        payload["job_id"] = job_id
        provider_id = str(payload.get("provider_id") or config.image.default_provider)
        if db.get_job(job_id) is None:
            db.insert_job(job_id, "image", provider_id, payload)
        generation.jobs._cancel_flags.setdefault(job_id, False)

        async def _run() -> None:
            await generation.generate_now(payload)

        background_tasks.add_task(_run)
        return db.get_job(job_id) or {"job_id": job_id, "status": "queued"}

    @app.get("/api/image/jobs/{job_id}")
    async def get_job(job_id: str):
        job = db.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return job

    @app.post("/api/image/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str):
        if db.get_job(job_id) is None:
            raise HTTPException(status_code=404, detail="job not found")
        return await generation.cancel_active(job_id)

    @app.get("/api/image/results")
    async def list_results(limit: int = 24, excluded: bool = False):
        return {"results": assets.list_results(limit, excluded)}

    @app.post("/api/image/results/{result_id}/exclude")
    async def exclude_result(result_id: str, body: AssetExcludeRequest):
        return assets.set_excluded(result_id, body.excluded)

    @app.delete("/api/image/results/{result_id}")
    async def delete_result(result_id: str):
        return assets.delete(result_id)

    @app.get("/api/image/results/{result_id}")
    async def get_result(result_id: str):
        result = generation.get_result(result_id)
        if result is None:
            raise HTTPException(status_code=404, detail="result not found")
        return result

    @app.get("/api/image/results/{result_id}/file")
    async def get_result_file(result_id: str):
        result = generation.get_result(result_id)
        if result is None:
            raise HTTPException(status_code=404, detail="result not found")
        image_path = Path(result["image_path"])
        if not image_path.is_file():
            raise HTTPException(status_code=404, detail="image not found")
        return FileResponse(image_path)

    @app.post("/api/prompt/enhance")
    async def enhance_prompt(body: EnhanceRequest):
        locks = characters.get_locks(body.character_id) if body.character_id else {}
        provider = llm_provider()
        # 画像モデルが残っていれば先に eject し、LLM だけを載せる。
        await residency.prepare(
            "llm",
            required_mb=config.image.llm_required_free_mb,
            eject_after_use=body.eject_after_use,
        )
        owner = None
        eject_event = None
        response: dict[str, Any] | None = None
        try:
            # prepare 成功後に所有権を取る。失敗しても finally でロックを返す。
            owner = gpu.acquire("llm")
            residency.bind_owner(owner)
            # 同役割の旧 Provider が残っていれば、ロード前に外す。
            resident = residency._residents.get("llm")
            if resident is not None and resident is not provider:
                await residency.adopt("llm", provider)
            await provider.load_model({})
            await residency.adopt("llm", provider)
            enhancer = PromptEnhancer(
                provider,
                SystemPromptManager(config.image.system_prompt_path),
                repair_attempts=config.image.json_repair_attempts,
            )
            payload = await enhancer.enhance(
                {
                    "user_input": body.user_input,
                    "mode": body.mode,
                    "prompt_format": body.prompt_format,
                    "identity_lock": locks,
                }
            )
            # 生成と複数視点でも同じ英訳を使えるように残す。
            if body.character_id:
                characters.save_lock_translations(
                    body.character_id, payload["identity_lock_en"]
                )
            composed = PromptComposer().compose(
                {
                    "llm_payload": payload,
                    # 日本語などの指示と Lock は、翻訳済みの英語版を合成する。
                    "identity_lock": payload["identity_lock_en"],
                    "user_input": payload["user_input_en"],
                    "fixed_positive": body.fixed_positive,
                    "fixed_negative": body.fixed_negative,
                    "prompt_format": body.prompt_format,
                    "auto_negative": (
                        config.image.auto_negative
                        if body.auto_negative is None
                        else body.auto_negative
                    ),
                }
            )
            db.execute(
                """
                INSERT INTO prompt_history (history_id, user_input, composed_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    f"prompt_{utc_now()}",
                    body.user_input,
                    json.dumps(composed, ensure_ascii=False),
                    utc_now(),
                ),
            )
            response = {
                "llm": payload,
                "composed": composed,
                "user_input": body.user_input,
            }
            return response
        finally:
            # finish が失敗しても GPU 所有権は必ず返す。
            try:
                eject_event = await residency.finish(
                    "llm",
                    provider,
                    owner_token=owner or residency._owner_token,
                )
            finally:
                if owner:
                    gpu.release("llm", owner)
            if response is not None:
                response["residency"] = {
                    "role": "llm",
                    "ejected": bool(eject_event and eject_event.get("ejected", True)),
                    "event": eject_event,
                }

    @app.get("/api/prompt/templates")
    async def prompt_templates():
        text = SystemPromptManager(config.image.system_prompt_path).load()
        return {"templates": [{"version": "v2", "body": text}]}

    @app.get("/api/prompt/history")
    async def prompt_history():
        return {"history": db.query("SELECT * FROM prompt_history ORDER BY created_at DESC")}

    @app.get("/api/llm/providers")
    async def llm_providers():
        return {
            "providers": [
                {"provider_id": "llama_cpp", "model_name": config.image.llm_model_name},
            ]
        }

    @app.get("/api/llm/status")
    async def llm_status():
        return await llm_provider().get_status()

    @app.get("/api/engines")
    async def engines_status(refresh: bool = False):
        # 独立 Python の import 確認は時間がかかるので、イベントループを止めない。
        return await asyncio.to_thread(engine_status, config, refresh=refresh)

    def _require_engine_operator(request: Request) -> None:
        """エンジン導入の操作は、画面操作か API トークンに限る。"""
        token = current_api_token()
        csrf_ok = _env_csrf_ok(request)
        token_ok = bool(token) and _token_matches(request, token)
        if not csrf_ok and not token_ok:
            raise HTTPException(
                status_code=401,
                detail="ローカル推論エンジンの導入には画面操作か API トークンが必要です。",
            )

    @app.post("/api/engines/install/cancel")
    async def engines_install_cancel(request: Request):
        _require_engine_operator(request)
        # 受け付けだけを返す。止まった結果は導入の応答で分かる。
        return {"cancel_requested": request_install_cancel()}

    @app.post("/api/engines/install")
    async def engines_install(request: Request, body: EngineInstallRequest):
        # バイナリ取得と独立環境作成は、画面操作か API トークンに限る。
        _require_engine_operator(request)
        # 同意なしではバイナリ取得も独立環境作成もしない。
        # 受付は同期で済ませ、スレッド開始前のキャンセルも届くようにする。
        reserve_install(consent=body.consent)
        # 接続が切れても受付を解放できるよう、スレッドは最後まで走らせる。
        return await asyncio.shield(
            asyncio.to_thread(
                run_reserved_install,
                config,
                llama=body.llama,
                diffusers=body.diffusers,
                hunyuan=body.hunyuan,
            )
        )

    @app.get("/api/ui/prefs")
    async def get_ui_prefs():
        return load_ui_prefs(config)

    @app.put("/api/ui/prefs")
    async def put_ui_prefs(body: UiPrefsRequest):
        payload = {
            key: value
            for key, value in body.model_dump().items()
            if value is not None
        }
        # LLM パスもここで残し、次回起動時に同じファイルを見る。
        return save_ui_prefs(config, payload)

    @app.get("/api/characters")
    async def list_characters():
        return {"characters": characters.list_characters()}

    @app.post("/api/characters")
    async def create_character(body: CharacterCreateRequest):
        return characters.create(body.name, body.profile)

    @app.get("/api/characters/{character_id}")
    async def get_character(character_id: str):
        return characters.get(character_id)

    @app.post("/api/characters/{character_id}/references")
    async def add_reference(character_id: str, body: ReferenceRequest):
        replace_view_ids: tuple[str, ...] = ()
        # left と left_side のような別名も、同じ方向として入れ替える。
        if body.replace and body.approved:
            file_name = VIEW_FILE_NAMES.get(str(body.view_id))
            replace_view_ids = tuple(
                view_id for view_id, name in VIEW_FILE_NAMES.items() if name == file_name
            )
        return characters.add_reference(
            character_id,
            body.image_path,
            view_id=body.view_id,
            approved=body.approved,
            replace_view_ids=replace_view_ids,
        )

    @app.get("/api/references/{reference_id}/file")
    async def reference_file(reference_id: str):
        row = db.query_one(
            "SELECT * FROM character_references WHERE reference_id = ?",
            (reference_id,),
        )
        if row is None:
            raise HTTPException(status_code=404, detail="reference not found")
        image_path = Path(row["image_path"]).resolve()
        allowed_roots = [
            config.storage.generated.resolve(),
            config.storage.characters.resolve(),
            config.storage.outputs.resolve(),
            config.storage.data.resolve(),
        ]
        if not image_path.is_file() or not any(
            image_path.is_relative_to(root) for root in allowed_roots
        ):
            raise HTTPException(status_code=404, detail="reference file not found")
        return FileResponse(image_path)

    @app.post("/api/characters/{character_id}/identity-lock")
    async def set_identity_lock(character_id: str, body: IdentityLockRequest):
        return characters.set_locks(character_id, body.locks)

    @app.post("/api/characters/{character_id}/loras/{lora_id}")
    async def bind_character_lora(character_id: str, lora_id: str, weight: float = 1.0):
        return characters.bind_lora(character_id, lora_id, weight)

    @app.get("/api/loras")
    async def list_loras():
        return {"loras": loras.list_loras()}

    @app.post("/api/loras")
    async def register_lora(body: LoraRegisterRequest):
        return loras.register(
            body.file_path,
            name=body.name,
            trigger_words=body.trigger_words,
            weight=body.weight,
        )

    @app.post("/api/loras/scan")
    async def scan_loras():
        return {"loras": loras.scan()}

    @app.get("/api/loras/compatibility")
    async def lora_compatibility(lora_id: str, architecture: str = "unknown"):
        return loras.compatibility(lora_id, architecture)

    @app.get("/api/loras/{lora_id}")
    async def get_lora(lora_id: str):
        return loras.get(lora_id)

    @app.post("/api/loras/training")
    async def start_training(body: TrainRequest, background_tasks: BackgroundTasks):
        params = dict(body.params)
        job = training.enqueue(body.dataset_id, params)

        async def _run() -> None:
            # 学習の前に推論モデルを外し、終了時は finish でロックを返す。
            await residency.prepare(
                "training",
                required_mb=config.image.required_free_mb,
            )
            owner = None
            try:
                owner = gpu.acquire("training")
                residency.bind_owner(owner)
                await asyncio.to_thread(training.run, job["job_id"], body.dataset_id, params)
            except Exception:
                # 失敗状態は TrainingManager 側で記録する。
                pass
            finally:
                # キャンセル再送でも finish とロック解放を中断しない。
                async def _cleanup_training() -> None:
                    try:
                        await residency.finish(
                            "training",
                            owner_token=owner or residency._owner_token,
                        )
                    finally:
                        if owner:
                            gpu.release("training", owner)

                await asyncio.shield(_cleanup_training())

        background_tasks.add_task(_run)
        return job

    @app.get("/api/loras/training/{job_id}")
    async def get_training(job_id: str):
        return training.get(job_id)

    @app.post("/api/loras/training/{job_id}/cancel")
    async def cancel_training(job_id: str):
        # プロセス停止待ちでイベントループを塞がない。
        return await asyncio.to_thread(training.cancel, job_id)

    @app.post("/api/datasets")
    async def create_dataset(body: DatasetRequest):
        return datasets.build(body.image_paths, body.character_id, body.captions)

    @app.post("/api/captions")
    async def create_caption(character_id: str, image_notes: str = ""):
        locks = characters.get_locks(character_id)
        return CaptionGenerator().generate(locks, image_notes)

    @app.get("/api/loras/training/{job_id}/evaluate")
    async def evaluate_training(job_id: str):
        job = training.get(job_id)
        return TrainingEvaluator().summarize(job.get("output_lora_id") or "", [])

    @app.post("/api/multiview/sessions")
    async def create_multiview(body: MultiViewCreateRequest):
        return multiview.create_session(body.character_id)

    @app.get("/api/multiview/sessions/{session_id}")
    async def get_multiview(session_id: str):
        return multiview.get_session(session_id)

    @app.post("/api/multiview/sessions/{session_id}/generate")
    async def generate_multiview(
        session_id: str,
        body: GenerateRequest,
        auto: bool = False,
        view: str | None = None,
    ):
        # auto は未承認を待たない。view は指定した方向だけを作る。
        return await multiview.generate_next(
            session_id, body.model_dump(), require_approval=not auto, view_id=view
        )

    @app.post("/api/multiview/results/{result_id}/approve")
    async def approve_multiview(result_id: str, approved: bool = True):
        return multiview.approve(result_id, approved)

    @app.post("/api/multiview/results/{result_id}/reopen")
    async def reopen_multiview(result_id: str):
        # 却下ビューを外し、同じ方向を再生成できるようにする。
        return multiview.reopen_rejected(result_id)

    @app.get("/api/gpu/status")
    async def gpu_status():
        payload = residency.status()
        # 旧クライアント向けに GPU 実測値もトップレベルへ残す。
        payload.update(payload.get("gpu") or {})
        return payload

    @app.post("/api/gpu/eject")
    async def gpu_eject():
        events = await residency.eject_all()
        return {"ejected": events, "status": residency.status()}

    @app.get("/api/threed/providers")
    async def list_threed_providers():
        items = []
        for provider_id in threed.router.list_provider_ids():
            provider = threed.router.create(provider_id)
            items.append(
                {
                    "provider_id": provider_id,
                    "status": await provider.get_status(),
                    "capabilities": await provider.get_capabilities(),
                    "models": await provider.list_models(),
                }
            )
        return {"providers": items}

    @app.post("/api/threed/inputs/prepare")
    async def prepare_threed_inputs(body: ThreeDJobRequest):
        job_id = "preview"
        if body.views:
            return threed.inputs.prepare(body.views, body.character_id, job_id)
        if body.character_id:
            return threed.inputs.extract_from_character(body.character_id, job_id)
        raise HTTPException(status_code=400, detail="character_id か views が必要です。")

    @app.post("/api/threed/jobs")
    async def create_threed_job(body: ThreeDJobRequest):
        return await threed.generate_now(body.model_dump())

    @app.post("/api/threed/jobs/start")
    async def start_threed_job(body: ThreeDJobRequest, background_tasks: BackgroundTasks):
        job = threed.create_job(body.model_dump())

        async def _run() -> None:
            try:
                await threed.run_job(job["job_id"])
            except Exception:
                # 失敗状態はジョブ側へ残す。
                pass

        background_tasks.add_task(_run)
        return job

    @app.get("/api/threed/jobs")
    async def list_threed_jobs(character_id: str | None = None):
        return {"jobs": threed.list_jobs(character_id)}

    @app.get("/api/threed/jobs/{job_id}")
    async def get_threed_job(job_id: str):
        job = threed.get_job(job_id)
        job["artifacts"] = [
            threed.artifacts.get(item) for item in job.get("output_artifact_ids") or []
        ]
        return job

    @app.post("/api/threed/jobs/{job_id}/cancel")
    async def cancel_threed_job(job_id: str):
        return await threed.cancel_active(job_id)

    @app.post("/api/threed/jobs/{job_id}/retry")
    async def retry_threed_job(job_id: str):
        created = threed.retry(job_id)
        return await threed.run_job(created["job_id"])

    @app.post("/api/threed/jobs/{job_id}/review")
    async def review_threed_job(job_id: str, body: ThreeDReviewRequest):
        return threed.review(job_id, body.action)

    @app.get("/api/threed/artifacts")
    async def list_threed_artifacts(character_id: str | None = None):
        if character_id:
            return {"artifacts": threed.artifacts.list_for_character(character_id)}
        return {"artifacts": threed.artifacts.list_all()}

    @app.get("/api/threed/artifacts/{artifact_id}")
    async def get_threed_artifact(artifact_id: str):
        artifact = threed.artifacts.get(artifact_id)
        artifact["stats"] = threed.artifacts.stats(artifact_id)
        return artifact

    @app.get("/api/threed/artifacts/{artifact_id}/file")
    async def get_threed_artifact_file(artifact_id: str):
        artifact = threed.artifacts.get(artifact_id)
        path = Path(artifact["file_path"])
        if not path.is_file():
            raise HTTPException(status_code=404, detail="artifact file not found")
        return FileResponse(path)

    @app.get("/api/threed/artifacts/{artifact_id}/compare")
    async def compare_threed_artifacts(
        artifact_id: str,
        other_id: str = Query(...),
    ):
        return threed.artifacts.compare(artifact_id, other_id)

    @app.post("/api/threed/export")
    async def export_threed(body: ThreeDExportRequest):
        return threed.export_artifact(body.artifact_id, body.format, body.settings)

    @app.get("/api/blender/status")
    async def blender_status():
        return blender.status()

    @app.post("/api/blender/path")
    async def blender_set_path(body: BlenderPathRequest):
        return blender.set_executable(body.executable)

    @app.post("/api/blender/open")
    async def blender_open(body: BlenderOpenRequest):
        return blender.open_artifact(body.artifact_id, gui=body.gui)

    @app.post("/api/blender/import")
    async def blender_import(body: BlenderImportRequest):
        return blender.reimport(
            body.file_path,
            body.character_id,
            body.source_artifact_id,
            body.generation_job_id,
        )

    @app.get("/api/blender/projects")
    async def blender_projects(character_id: str | None = None):
        return {"projects": blender.list_projects(character_id)}

    @app.post("/api/blender/projects/{project_id}/backup")
    async def blender_backup(project_id: str):
        return blender.backup_project(project_id)

    @app.get("/api/setup")
    async def setup_status():
        state = load_setup(config)
        models = registry_payload(config)
        missing = [item["id"] for item in models if not item["ready"]]
        env_status = public_env_status(config)
        return {
            "first_launch": not state["completed"],
            "setup": state,
            "models": models,
            "missing_models": missing,
            "hf_token_set": env_status["hf_token_set"],
        }

    @app.get("/api/env")
    async def get_env_settings():
        return public_env_status(config)

    @app.put("/api/env")
    async def put_env_settings(request: Request, body: EnvSettingsRequest):
        # 無認証の直接 PUT では環境変数を書き換えさせない。
        token = current_api_token()
        csrf_ok = _env_csrf_ok(request)
        token_ok = bool(token) and _token_matches(request, token)
        if not csrf_ok and not token_ok:
            raise HTTPException(status_code=401, detail="環境変数の変更には画面操作か API トークンが必要です。")
        # トークン消去は、現在のトークン提示があるときだけ許可する。
        clearing_token = "MODELFORGE_API_TOKEN" in (body.clear or []) or (
            "MODELFORGE_API_TOKEN" in (body.values or {})
            and not str((body.values or {}).get("MODELFORGE_API_TOKEN") or "").strip()
            and bool(token)
        )
        if clearing_token and not token_ok:
            raise HTTPException(status_code=401, detail="API トークンの消去には現在のトークンが必要です。")
        return save_env_settings(config, body.values, body.clear)

    @app.post("/api/setup/complete")
    async def setup_complete(body: SetupCompleteRequest):
        return save_setup(
            config,
            {"completed": True, "skipped_download": body.skipped_download},
        )

    @app.get("/api/models/registry")
    async def list_registry_models():
        return {"models": registry_payload(config)}

    @app.post("/api/models/{model_id}/download")
    async def start_model_download(model_id: str, body: ModelDownloadRequest):
        model = get_model(load_registry(config.registry_path), model_id)
        # ライセンス未確認はジョブ開始前に拒否する。
        ensure_download_allowed(
            model,
            DownloadConsent(
                accept_license=body.accept_license,
                allow_disabled=body.allow_disabled,
            ),
        )
        job_id = f"dl_{uuid4().hex[:12]}"
        download_jobs[job_id] = {
            "job_id": job_id,
            "model_id": model_id,
            "status": "queued",
            "error": None,
            "files": [],
            "progress": 0.0,
            "filename": None,
            "file_index": 0,
            "file_count": 0,
            "downloaded_bytes": 0,
            "total_bytes": None,
        }

        def _on_progress(payload: dict[str, Any]) -> None:
            # 取得スレッドから画面用の進捗だけを上書きする。
            job = download_jobs[job_id]
            for key in (
                "progress",
                "filename",
                "file_index",
                "file_count",
                "downloaded_bytes",
                "total_bytes",
            ):
                if key in payload and payload[key] is not None:
                    job[key] = payload[key]

        async def _run() -> None:
            download_jobs[job_id]["status"] = "running"
            try:
                result = await asyncio.to_thread(
                    download_model,
                    model,
                    config,
                    DownloadConsent(
                        accept_license=body.accept_license,
                        allow_disabled=body.allow_disabled,
                    ),
                    variant_id=body.variant,
                    force=body.force,
                    on_progress=_on_progress,
                )
                download_jobs[job_id]["status"] = "completed"
                download_jobs[job_id]["progress"] = 1.0
                download_jobs[job_id]["files"] = [
                    {"path": str(item.path), "skipped": item.skipped}
                    for item in result.files
                ]
            except Exception as exc:
                download_jobs[job_id]["status"] = "failed"
                download_jobs[job_id]["error"] = str(exc)

        asyncio.create_task(_run())
        return download_jobs[job_id]

    @app.get("/api/models/downloads/{job_id}")
    async def get_model_download(job_id: str):
        job = download_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="download job not found")
        return job

    @app.get("/api/logs")
    async def list_logs():
        prompts = db.query(
            "SELECT history_id, user_input, created_at FROM prompt_history ORDER BY created_at DESC LIMIT 50"
        )
        jobs = db.query(
            "SELECT job_id, job_type, status, created_at FROM generation_jobs ORDER BY created_at DESC LIMIT 50"
        )
        threed_jobs = threed.list_jobs()[-50:]
        return {
            "prompts": prompts,
            "image_jobs": jobs,
            "threed_jobs": [
                {
                    "job_id": item["job_id"],
                    "status": item["status"],
                    "provider_id": item["provider_id"],
                    "created_at": item["created_at"],
                }
                for item in threed_jobs
            ],
        }

    return app


def _allowed_request_hosts() -> set[str]:
    """API が受け付ける Host 名。外部 bind 時は LAN 名も足す。"""
    hosts = {"127.0.0.1", "localhost", "::1", "testserver"}
    extra = os.environ.get("MODELFORGE_ALLOWED_HOSTS", "")
    for item in extra.split(","):
        name = item.strip().lower().strip("[]")
        # 追加許可は空要素を捨てる。
        if name:
            hosts.add(name)
    bind = os.environ.get("MODELFORGE_BIND_HOST", "127.0.0.1").strip().lower().strip("[]")
    loopback = bind in {"", "127.0.0.1", "localhost", "::1"}
    # ループバック待ち受けでは、従来どおりローカル Host だけを許す。
    if loopback:
        return hosts
    if bind not in {"0.0.0.0", "::"}:
        hosts.add(bind)
    hosts.update(_local_interface_hosts())
    return hosts


def _local_interface_hosts() -> set[str]:
    """このマシンのホスト名とインターフェース IP を集める。"""
    found: set[str] = set()
    try:
        hostname = socket.gethostname().strip().lower()
        if hostname:
            found.add(hostname)
        fqdn = socket.getfqdn().strip().lower()
        if fqdn:
            found.add(fqdn)
    except OSError:
        hostname = ""
    names = [hostname] if hostname else []
    names.append("localhost")
    for name in names:
        try:
            for info in socket.getaddrinfo(name, None):
                address = str(info[4][0]).split("%")[0].lower()
                if address:
                    found.add(address)
        except OSError:
            continue
    # 既定経路のローカル IP も、名前解決に出ない環境向けに足す。
    for family, probe in ((socket.AF_INET, "8.8.8.8"), (socket.AF_INET6, "2001:4860:4860::8888")):
        try:
            sock = socket.socket(family, socket.SOCK_DGRAM)
            sock.connect((probe, 80))
            address = str(sock.getsockname()[0]).split("%")[0].lower()
            sock.close()
            if address:
                found.add(address)
        except OSError:
            continue
    cleaned: set[str] = set()
    for item in found:
        try:
            parsed = ipaddress.ip_address(item)
            cleaned.add(str(parsed))
        except ValueError:
            cleaned.add(item)
    return cleaned
