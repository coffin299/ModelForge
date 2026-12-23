"""学習ジョブ管理。実学習は外部 Worker に委譲する。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from modelforge.config import AppConfig
from modelforge.db.store import Database, new_id, utc_now
from modelforge.errors import TrainingError
from modelforge.gpu.manager import GpuResourceManager
from modelforge.lora.service import LoraService
from modelforge.procutil import (
    attach_process_group,
    process_group_kwargs,
    process_group_stopped,
    request_cancel,
    wait_process,
)


class TrainingManager:
    """学習の開始、状態、キャンセル、成果物登録を扱う。"""

    def __init__(
        self,
        db: Database,
        config: AppConfig,
        gpu: GpuResourceManager,
        loras: LoraService,
    ) -> None:
        self.db = db
        self.config = config
        self.gpu = gpu
        self.loras = loras
        # 実行中の外部学習プロセス。キャンセル時に止める。
        self._process: subprocess.Popen[str] | None = None
        self._active_job_id: str | None = None
        self._cancel_flags: dict[str, bool] = {}

    def enqueue(self, dataset_id: str, params: dict[str, Any]) -> dict[str, Any]:
        """学習ジョブを queued で登録し、すぐ job_id を返す。"""
        dataset = self.db.query_one(
            "SELECT * FROM lora_training_datasets WHERE dataset_id = ?",
            (dataset_id,),
        )
        if dataset is None:
            raise TrainingError(f"データセットが見つかりません: {dataset_id}")
        job_id = new_id("train")
        now = utc_now()
        log_path = self.config.storage.runtime / f"{job_id}.log"
        self.db.execute(
            """
            INSERT INTO lora_training_jobs (
                job_id, dataset_id, status, params_json, output_lora_id,
                log_path, error_message, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                dataset_id,
                "queued",
                json.dumps(params, ensure_ascii=False),
                None,
                str(log_path),
                None,
                now,
                now,
            ),
        )
        self._cancel_flags[job_id] = False
        return self.get(job_id)

    def start(self, dataset_id: str, params: dict[str, Any]) -> dict[str, Any]:
        """テスト向けに登録から完了まで同期実行する。"""
        job = self.enqueue(dataset_id, params)
        return self.run(job["job_id"], dataset_id, params, acquire_gpu=True)

    def run(
        self,
        job_id: str,
        dataset_id: str,
        params: dict[str, Any],
        acquire_gpu: bool = False,
    ) -> dict[str, Any]:
        """登録済みジョブを実行する。API 経路では GPU を呼び出し側が持つ。"""
        dataset = self.db.query_one(
            "SELECT * FROM lora_training_datasets WHERE dataset_id = ?",
            (dataset_id,),
        )
        if dataset is None:
            raise TrainingError(f"データセットが見つかりません: {dataset_id}")
        trainer = os.environ.get("MODELFORGE_LORA_TRAINER", "").strip()
        mock = bool(params.get("mock"))
        owner = None
        log_path = Path(self.get(job_id).get("log_path") or "")
        self._cancel_flags.setdefault(job_id, False)
        self._active_job_id = job_id
        # 実行開始を記録し、キャンセル API から見えるようにする。
        self.db.execute(
            """
            UPDATE lora_training_jobs
            SET status = ?, updated_at = ?
            WHERE job_id = ?
            """,
            ("running", utc_now(), job_id),
        )
        try:
            if acquire_gpu:
                self.gpu.ensure_can_start("training")
                # 学習開始時だけ GPU 所有権を取る。
                owner = self.gpu.acquire("training")
            if self._cancel_flags.get(job_id):
                raise TrainingError("学習ジョブはキャンセルされました。")
            if mock:
                output = self._run_mock(job_id, dataset["dataset_path"])
            elif trainer:
                output = self._run_external(
                    trainer,
                    dataset["dataset_path"],
                    params,
                    log_path,
                    job_id,
                )
            else:
                raise TrainingError(
                    "学習 Worker が未設定です。MODELFORGE_LORA_TRAINER を指定するか mock を使ってください。"
                )
            if self._cancel_flags.get(job_id):
                raise TrainingError("学習ジョブはキャンセルされました。")
            registered = self.loras.register(str(output), name=output.stem)
            self.db.execute(
                """
                UPDATE lora_training_jobs
                SET status = ?, output_lora_id = ?, updated_at = ?
                WHERE job_id = ?
                """,
                ("completed", registered["lora_id"], utc_now(), job_id),
            )
        except Exception as exc:
            status = "cancelled" if self._cancel_flags.get(job_id) else "failed"
            self.db.execute(
                """
                UPDATE lora_training_jobs
                SET status = ?, error_message = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (status, str(exc), utc_now(), job_id),
            )
            raise
        finally:
            # 取得できた所有者だけが GPU を解放する。
            if owner:
                self.gpu.release("training", owner)
            self._process = None
            self._active_job_id = None
        return self.get(job_id)

    def get(self, job_id: str) -> dict[str, Any]:
        row = self.db.query_one(
            "SELECT * FROM lora_training_jobs WHERE job_id = ?",
            (job_id,),
        )
        if row is None:
            raise TrainingError(f"学習ジョブが見つかりません: {job_id}")
        return row

    def cancel(self, job_id: str) -> dict[str, Any]:
        """キャンセルフラグを立て、実行中 Worker があれば止める。"""
        job = self.get(job_id)
        # 完了済み・失敗済みの学習結果を cancelled で塗り替えない。
        if job["status"] in {"completed", "failed", "cancelled"}:
            return job
        self._cancel_flags[job_id] = True
        process = self._process
        stopped = True
        # 実行中の外部学習は子プロセスごと止める。再送でも停止確認はする。
        if process is not None and self._active_job_id == job_id:
            stopped = request_cancel(process)
            if not stopped:
                stopped = process_group_stopped(process)
        if not stopped:
            self.db.execute(
                """
                UPDATE lora_training_jobs
                SET status = ?, updated_at = ?
                WHERE job_id = ?
                """,
                ("cancelling", utc_now(), job_id),
            )
            payload = self.get(job_id)
            payload["stopped"] = False
            return payload
        self.db.execute(
            """
            UPDATE lora_training_jobs
            SET status = ?, updated_at = ?
            WHERE job_id = ?
            """,
            ("cancelled", utc_now(), job_id),
        )
        payload = self.get(job_id)
        payload["stopped"] = True
        return payload

    def _run_mock(self, job_id: str, dataset_path: str) -> Path:
        output_dir = Path(dataset_path) / "trained"
        output_dir.mkdir(parents=True, exist_ok=True)
        output = output_dir / f"{job_id}.safetensors"
        # 実重みではないテスト用ダミー。Git 管理対象外ディレクトリへ置く。
        output.write_bytes(b"MOCK_LORA")
        return output

    def _run_external(
        self,
        trainer: str,
        dataset_path: str,
        params: dict[str, Any],
        log_path: Path,
        job_id: str,
    ) -> Path:
        output = Path(dataset_path) / "trained" / "character.safetensors"
        output.parent.mkdir(parents=True, exist_ok=True)
        timeout_seconds = int(os.environ.get("MODELFORGE_TRAIN_TIMEOUT", "3600"))
        command = [trainer, "--dataset", dataset_path, "--output", str(output)]
        # .py の Worker は現在の interpreter で起動する。
        if trainer.lower().endswith(".py"):
            command = [
                sys.executable,
                trainer,
                "--dataset",
                dataset_path,
                "--output",
                str(output),
            ]
        # シェル連結せず、キャンセル可能なプロセスグループとして起動する。
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            **process_group_kwargs(),
        )
        # 親死亡後も子を止められるよう、起動直後にグループ ID を残す。
        attach_process_group(process)
        self._process = process
        try:
            stdout, stderr = wait_process(
                process,
                timeout_seconds,
                cancelled=lambda: bool(self._cancel_flags.get(job_id)),
            )
        except InterruptedError as exc:
            raise TrainingError("学習ジョブはキャンセルされました。") from exc
        except TimeoutError as exc:
            raise TrainingError("外部学習 Worker が制限時間内に終わりませんでした。") from exc
        log_path.write_text((stdout or "") + "\n" + (stderr or ""), encoding="utf-8")
        if self._cancel_flags.get(job_id):
            raise TrainingError("学習ジョブはキャンセルされました。")
        if process.returncode != 0 or not output.is_file():
            raise TrainingError("外部学習 Worker が失敗しました。")
        return output
