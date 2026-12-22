"""SQLite への読み書き。画像本体は保存しない。"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from modelforge.errors import ConfigError


def utc_now() -> str:
    """UTC の ISO 時刻を返す。"""
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    """接頭辞付きの識別子を作る。"""
    return f"{prefix}_{uuid4().hex[:12]}"


class Database:
    """アプリ用 SQLite ラッパー。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        # 親ディレクトリが無ければ作る。
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        """行を辞書で扱える接続を返す。"""
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _init_schema(self) -> None:
        """schema.sql を適用する。"""
        schema_path = Path(__file__).with_name("schema.sql")
        if not schema_path.is_file():
            raise ConfigError("DB スキーマが見つかりません。")
        sql = schema_path.read_text(encoding="utf-8")
        connection = self.connect()
        try:
            connection.executescript(sql)
            connection.commit()
        finally:
            connection.close()

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        """更新系 SQL を実行する。"""
        connection = self.connect()
        try:
            connection.execute(sql, params)
            connection.commit()
        finally:
            connection.close()

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """参照系 SQL を辞書の配列で返す。"""
        connection = self.connect()
        try:
            rows = connection.execute(sql, params).fetchall()
        finally:
            connection.close()
        return [dict(row) for row in rows]

    def query_one(
        self,
        sql: str,
        params: tuple[Any, ...] = (),
    ) -> dict[str, Any] | None:
        """1 件だけ返す。無ければ None。"""
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def upsert_json(
        self,
        table: str,
        key_name: str,
        key_value: str,
        payload: dict[str, Any],
        extra: dict[str, Any] | None = None,
    ) -> None:
        """単純な JSON 保存用。呼び出し側が SQL を組み立てる補助。"""
        # 汎用 upsert は誤用しやすいので、用途を限定したメソッドを使う。
        raise NotImplementedError

    def insert_job(
        self,
        job_id: str,
        job_type: str,
        provider_id: str | None,
        request: dict[str, Any],
    ) -> None:
        """ジョブを queued で登録する。"""
        now = utc_now()
        self.execute(
            """
            INSERT INTO generation_jobs (
                job_id, job_type, provider_id, status, request_json,
                progress, error_message, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                job_type,
                provider_id,
                "queued",
                json.dumps(request, ensure_ascii=False),
                0.0,
                None,
                now,
                now,
            ),
        )

    def update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        progress: float | None = None,
        error_message: str | None = None,
    ) -> None:
        """ジョブ状態を更新する。"""
        current = self.get_job(job_id)
        if current is None:
            return
        self.execute(
            """
            UPDATE generation_jobs
            SET status = ?, progress = ?, error_message = ?, updated_at = ?
            WHERE job_id = ?
            """,
            (
                status or current["status"],
                current["progress"] if progress is None else progress,
                current["error_message"] if error_message is None else error_message,
                utc_now(),
                job_id,
            ),
        )

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        """ジョブを 1 件返す。"""
        return self.query_one(
            "SELECT * FROM generation_jobs WHERE job_id = ?",
            (job_id,),
        )
