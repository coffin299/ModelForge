"""Diffusers 独立 Worker への接続。本体環境へ推論ライブラリを入れない。"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from modelforge.config import load_config
from modelforge.engines.llama_runtime import diffusers_python
from modelforge.errors import ProviderError
from modelforge.image.providers.base import ImageGenerationProvider
from modelforge.image.scan import lacks_diffusion_weights
from modelforge.threed.providers.worker import (
    cancel_worker,
    run_worker,
    run_worker_job,
    worker_process_state,
)

# 独立環境には本体が入っていないので、Worker はファイルパスで起動する。
_WORKER_SCRIPT = Path(__file__).resolve().parents[2] / "workers" / "diffusers_worker.py"
# 生成スレッドの実体を追跡する。asyncio 側のキャンセルではスレッドは止まらない。
_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="modelforge-diffusers")
_JOBS_LOCK = threading.Lock()
# job_id -> (生成 Future, キャンセル旗)。
_JOBS: dict[str, tuple[Future, threading.Event]] = {}
# キャンセル済みジョブの停止を eject 前に待つ上限。
_CANCEL_WAIT_SECONDS = 8.0
# 参照画像の生成に必要な、共通の画像エンコーダとアダプタ（どちらか一方でよい）。
_ADAPTER_ENCODER = (
    "models/image_encoder/config.json",
    "models/image_encoder/model.safetensors",
)
_ADAPTER_WEIGHTS = (
    "sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors",
    "models/ip-adapter-plus_sd15.safetensors",
)


def ip_adapter_dir() -> Path | None:
    """取得済みの IP-Adapter の場所を返す。揃っていなければ None。"""
    root = load_config().storage.models / "ip-adapter"
    if not all((root / name).is_file() for name in _ADAPTER_ENCODER):
        return None
    if not any((root / name).is_file() for name in _ADAPTER_WEIGHTS):
        return None
    return root


def running_generate_jobs() -> list[str]:
    """Worker がまだ VRAM を持ち得る生成ジョブを返す。"""
    with _JOBS_LOCK:
        items = list(_JOBS.items())
    running: list[str] = []
    for job_id, (future, _event) in items:
        state = worker_process_state(job_id)
        # 起動前や起動準備中も、実行中として扱う。
        if state == "running" or (state == "none" and not future.done()):
            running.append(job_id)
            continue
        if future.done():
            with _JOBS_LOCK:
                _JOBS.pop(job_id, None)
    return running


def _wait_cancelled_jobs() -> list[str]:
    """キャンセル済みジョブの停止を少し待ち、残った実行中ジョブを返す。"""
    deadline = time.time() + _CANCEL_WAIT_SECONDS
    while True:
        running = running_generate_jobs()
        with _JOBS_LOCK:
            cancelling = any(
                job_id in _JOBS and _JOBS[job_id][1].is_set() for job_id in running
            )
        # キャンセルしていないジョブは待たずに未解放と返す。
        if not cancelling or time.time() >= deadline:
            return running
        time.sleep(0.05)


class DiffusersWorkerProvider(ImageGenerationProvider):
    """別プロセスの Worker を起動する。torch が無ければ失敗を返す。"""

    provider_type = "diffusers"

    def __init__(self, output_dir: Path, provider_id: str = "diffusers") -> None:
        self.provider_id = provider_id
        self.output_dir = output_dir

    def _python(self) -> str:
        """独立 Worker Python を返す。本体 Python へは倒さない。"""
        config = load_config()
        python = diffusers_python(config)
        if python is None:
            raise ProviderError(
                "Diffusers Worker 用 Python がありません。"
                " 設定画面からローカル推論エンジンを導入してください。"
            )
        return str(python)

    def _worker_env(self) -> dict[str, str]:
        """Worker の子プロセスにも pycache を書かせない。"""
        return {"PYTHONDONTWRITEBYTECODE": "1"}

    def _worker_args(self, command: str) -> list[str]:
        """状態確認と同じ隔離条件で、Worker スクリプトを起動する引数を返す。"""
        # -I で PYTHONPATH と user site を無視し、表示と実行の import 先を揃える。
        # -I は PYTHONUTF8 も無視するので、本体と同じ文字コードを明示する。
        return [
            "-I", "-B", "-X", f"utf8={sys.flags.utf8_mode}",
            str(_WORKER_SCRIPT), command,
        ]

    async def get_status(self) -> dict[str, Any]:
        try:
            completed = await asyncio.to_thread(
                run_worker_job,
                f"status-{self.provider_id}",
                self._python(),
                self._worker_args("status"),
                None,
                15,
                self._worker_env(),
            )
        except (OSError, TimeoutError, ProviderError) as exc:
            return {
                "provider_id": self.provider_id,
                "available": False,
                "detail": str(exc),
            }
        available = completed.returncode == 0
        return {
            "provider_id": self.provider_id,
            "available": available,
            "detail": (completed.stdout or completed.stderr).strip(),
        }

    async def get_capabilities(self) -> dict[str, Any]:
        status = await self.get_status()
        available = bool(status.get("available"))
        return {
            "txt2img": available,
            "img2img": False,
            "lora": available,
            "vae": available,
            "cancel": True,
            "reference_images": available and ip_adapter_dir() is not None,
        }

    async def list_models(self) -> list[dict[str, Any]]:
        return []

    async def generate(self, request: dict[str, Any]) -> dict[str, Any]:
        job_id = str(request.get("job_id"))
        output_path = self.output_dir / job_id / "result.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(request)
        payload["output_path"] = str(output_path)
        # 参照画像は、利用者が「参照画像に似せる」を指定した生成だけで使う。
        adapter = ip_adapter_dir() if request.get("use_reference") else None
        if adapter is None:
            payload.pop("reference_images", None)
        else:
            payload["ip_adapter_dir"] = str(adapter)
        checkpoint = Path(str(request.get("checkpoint") or ""))
        # 3D モデルなどは、Worker の難解なエラーになる前に理由を示して断る。
        if checkpoint.is_file() and lacks_diffusion_weights(checkpoint):
            raise ProviderError(
                "指定されたファイルは Stable Diffusion の Checkpoint ではありません"
                f"（3D モデルは使えません）: {checkpoint}。"
                " SD 1.5 / SDXL の単一ファイル Checkpoint を指定してください。"
            )
        python = self._python()
        cancel_event = threading.Event()
        future = _EXECUTOR.submit(
            run_worker_job,
            job_id,
            python,
            self._worker_args("generate"),
            payload,
            int(request.get("timeout_seconds") or 900),
            self._worker_env(),
            cancel_event,
        )
        with _JOBS_LOCK:
            _JOBS[job_id] = (future, cancel_event)
        try:
            completed = await asyncio.wrap_future(future)
        except asyncio.CancelledError:
            # タスクの割り込みを Worker へ伝え、生成を続けさせない。
            cancel_event.set()
            raise
        except (TimeoutError, ProviderError) as exc:
            raise ProviderError(str(exc)) from exc
        finally:
            running_generate_jobs()
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            raise ProviderError(
                "Diffusers Worker が利用できません。"
                + (f" {detail}" if detail else "")
            )
        return json.loads(completed.stdout)

    async def mirror(self, source: Path, destination: Path) -> None:
        """独立環境の Pillow で左右反転する。GPU は使わない。"""
        completed = await asyncio.to_thread(
            run_worker,
            self._python(),
            self._worker_args("mirror"),
            {"source": str(source), "output_path": str(destination)},
            60,
            self._worker_env(),
        )
        # 出力が無いものを反転済みにしない。
        if completed.returncode != 0 or not destination.is_file():
            detail = (completed.stderr or completed.stdout or "").strip()
            raise ProviderError(f"画像を左右反転できませんでした。{detail}")

    async def get_job_status(self, job_id: str) -> dict[str, Any]:
        return {"job_id": job_id, "status": "unknown"}

    async def cancel(self, job_id: str) -> dict[str, Any]:
        with _JOBS_LOCK:
            entry = _JOBS.get(job_id)
        if entry is not None:
            future, cancel_event = entry
            cancel_event.set()
            # 未開始ならここで取り消せる。実行中には効かない。
            future.cancel()
        # 実行中 Worker があればプロセスグループごと止める。
        stopped = await asyncio.to_thread(cancel_worker, job_id)
        if not stopped and entry is not None:
            running = await asyncio.to_thread(running_generate_jobs)
            stopped = job_id not in running
        # 止まっていないのに cancelled と申告しない。
        status = "cancelled" if stopped else "cancelling"
        return {"job_id": job_id, "status": status, "stopped": stopped}

    async def load_model(self, config: dict[str, Any] | None = None) -> dict[str, Any]:
        """Diffusers は generate 時に Worker プロセス内でロードする。"""
        status = await self.get_status()
        # この時点では常駐モデルが無いので、ロード済みとは申告しない。
        return {
            "provider_id": self.provider_id,
            "loaded": False,
            "ready": bool(status.get("available")),
            "detail": config or {},
        }

    async def unload_model(self) -> dict[str, Any]:
        """Worker プロセス終了で VRAM が解放される。実行中なら解放と申告しない。"""
        running = await asyncio.to_thread(_wait_cancelled_jobs)
        if running:
            return {
                "provider_id": self.provider_id,
                "loaded": True,
                "ejected": False,
                "unload_kind": "worker",
                "warning": (
                    "Diffusers の生成 Worker が実行中のため Eject できません: "
                    + ", ".join(running)
                ),
            }
        return {
            "provider_id": self.provider_id,
            "loaded": False,
            "ejected": True,
            "unload_kind": "worker",
        }
