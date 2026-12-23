"""非同期ジョブの状態管理。"""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable

from modelforge.db.store import Database, new_id
from modelforge.errors import JobError


class JobScheduler:
    """生成や学習をバックグラウンド実行する。"""

    def __init__(self, db: Database) -> None:
        self.db = db
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._cancel_flags: dict[str, bool] = {}

    def create_job(
        self,
        job_type: str,
        provider_id: str | None,
        request: dict[str, Any],
    ) -> str:
        job_id = new_id("job")
        self.db.insert_job(job_id, job_type, provider_id, request)
        self._cancel_flags[job_id] = False
        return job_id

    def start(
        self,
        job_id: str,
        runner: Callable[[str], Awaitable[None]],
    ) -> None:
        if job_id in self._tasks:
            raise JobError(f"ジョブは既に開始されています: {job_id}")
        self._cancel_flags.setdefault(job_id, False)
        self._tasks[job_id] = asyncio.create_task(self._run(job_id, runner))

    async def _run(
        self,
        job_id: str,
        runner: Callable[[str], Awaitable[None]],
    ) -> None:
        self.db.update_job(job_id, status="running", progress=0.05)
        try:
            if self._cancel_flags.get(job_id):
                self.db.update_job(job_id, status="cancelled", progress=0)
                return
            await runner(job_id)
            if self._cancel_flags.get(job_id):
                self.db.update_job(job_id, status="cancelled")
                return
            current = self.db.get_job(job_id)
            if current and current["status"] == "running":
                self.db.update_job(job_id, status="completed", progress=1.0)
        except Exception as exc:  # noqa: BLE001 - ジョブ失敗を状態へ残す
            # キャンセル済みなら failed で上書きしない。
            status = "cancelled" if self._cancel_flags.get(job_id) else "failed"
            self.db.update_job(job_id, status=status, error_message=str(exc))

    def request_cancel(self, job_id: str) -> dict[str, Any]:
        job = self.db.get_job(job_id)
        if job is None:
            raise JobError(f"ジョブが見つかりません: {job_id}")
        # 完了済みジョブの状態はキャンセルで塗り替えない。
        if job["status"] in {"completed", "failed", "cancelled"}:
            return job
        already = bool(self._cancel_flags.get(job_id)) or job["status"] == "cancelling"
        self._cancel_flags[job_id] = True
        task = self._tasks.get(job_id)
        # 初回だけ割り込み、再送ではタスクを重ねて止めない。
        if not already and task and not task.done():
            task.cancel()
        if job["status"] not in {"completed", "failed"}:
            self.db.update_job(job_id, status="cancelling")
        return self.db.get_job(job_id) or job

    def is_cancelled(self, job_id: str) -> bool:
        return bool(self._cancel_flags.get(job_id))
