"""複数ビューの順次生成セッション。"""

from __future__ import annotations

import json
from typing import Any

from modelforge.character.service import CharacterService
from modelforge.db.store import Database, new_id, utc_now
from modelforge.errors import JobError
from modelforge.image.generation import GenerationManager
from modelforge.multiview.planner import ViewPlanner
from modelforge.multiview.validator import ViewValidator


class MultiViewService:
    """承認済み画像を後続ビューの参照候補として残す。"""

    def __init__(
        self,
        db: Database,
        generation: GenerationManager,
        characters: CharacterService,
    ) -> None:
        self.db = db
        self.generation = generation
        self.characters = characters
        self.planner = ViewPlanner()
        self.validator = ViewValidator()

    def create_session(self, character_id: str | None = None) -> dict[str, Any]:
        session_id = new_id("mview")
        plan = self.planner.plan()
        now = utc_now()
        self.db.execute(
            """
            INSERT INTO multiview_sessions (
                session_id, character_id, status, plan_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                character_id,
                "planned",
                json.dumps(plan, ensure_ascii=False),
                now,
                now,
            ),
        )
        return self.get_session(session_id)

    def get_session(self, session_id: str) -> dict[str, Any]:
        row = self.db.query_one(
            "SELECT * FROM multiview_sessions WHERE session_id = ?",
            (session_id,),
        )
        if row is None:
            raise JobError(f"セッションが見つかりません: {session_id}")
        row["plan"] = json.loads(row.pop("plan_json"))
        row["results"] = self.db.query(
            "SELECT * FROM multiview_results WHERE session_id = ? ORDER BY created_at",
            (session_id,),
        )
        return row

    async def generate_next(
        self,
        session_id: str,
        request: dict[str, Any],
    ) -> dict[str, Any]:
        session = self.get_session(session_id)
        # 未承認または却下の結果が残っている間は次方向へ進まない。
        pending = [
            item
            for item in session["results"]
            if item.get("approved") not in {1, True}
        ]
        if pending:
            raise JobError("直前ビューが未承認のため、次の方向を生成できません。")
        done = {item["view_id"] for item in session["results"]}
        next_view = next((view for view in session["plan"] if view["view_id"] not in done), None)
        if next_view is None:
            raise JobError("すべてのビューが生成済みです。")
        approved_refs = [
            item["image_path"]
            for item in session["results"]
            if item.get("approved")
        ]
        payload = dict(request)
        payload["view_id"] = next_view["view_id"]
        llm_payload = request.get("llm_payload") or {}
        views = llm_payload.get("views") if isinstance(llm_payload, dict) else None
        # Planner 出力があれば、そのビュー専用プロンプトを使う。
        if isinstance(views, dict):
            payload["positive_prompt"] = request.get("positive_prompt", "")
        else:
            payload["positive_prompt"] = (
                f"{request.get('positive_prompt', '')}, {next_view['camera_angle']}, "
                f"{next_view['framing']}"
            ).strip(", ")
        payload["reference_images"] = approved_refs
        generated = await self.generation.generate_now(payload)
        validation = self.validator.validate(generated.get("image_path"), next_view)
        result_id = new_id("mvres")
        self.db.execute(
            """
            INSERT INTO multiview_results (
                result_id, session_id, view_id, image_path, validation_json, approved, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result_id,
                session_id,
                next_view["view_id"],
                generated.get("image_path"),
                json.dumps(validation, ensure_ascii=False),
                None,
                utc_now(),
            ),
        )
        self.db.execute(
            "UPDATE multiview_sessions SET status = ?, updated_at = ? WHERE session_id = ?",
            ("in_progress", utc_now(), session_id),
        )
        return {
            "session_id": session_id,
            "result_id": result_id,
            "view": next_view,
            "generation": generated,
            "validation": validation,
        }

    def approve(self, result_id: str, approved: bool) -> dict[str, Any]:
        row = self.db.query_one(
            "SELECT * FROM multiview_results WHERE result_id = ?",
            (result_id,),
        )
        if row is None:
            raise JobError(f"結果が見つかりません: {result_id}")
        self.db.execute(
            "UPDATE multiview_results SET approved = ? WHERE result_id = ?",
            (1 if approved else 0, result_id),
        )
        session = self.get_session(row["session_id"])
        if approved and session.get("character_id") and row.get("image_path"):
            self.characters.add_reference(
                session["character_id"],
                row["image_path"],
                view_id=row["view_id"],
                approved=True,
            )
        row["approved"] = 1 if approved else 0
        return row

    def reopen_rejected(self, result_id: str) -> dict[str, Any]:
        """却下したビューを外し、同じ方向を再生成できるようにする。"""
        row = self.db.query_one(
            "SELECT * FROM multiview_results WHERE result_id = ?",
            (result_id,),
        )
        if row is None:
            raise JobError(f"結果が見つかりません: {result_id}")
        if row.get("approved") not in {0, False}:
            raise JobError("却下済みのビューだけ再生成できます。")
        self.db.execute(
            "DELETE FROM multiview_results WHERE result_id = ?",
            (result_id,),
        )
        return self.get_session(row["session_id"])
