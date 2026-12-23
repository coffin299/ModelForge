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
from modelforge.threed.inputs import VIEW_FILE_NAMES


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
        cleaned = str(character_id or "").strip() or None
        # 存在しないキャラクターではセッションを作らない。
        if cleaned:
            self.characters.get(cleaned)
        character_id = cleaned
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
        require_approval: bool = True,
        view_id: str | None = None,
    ) -> dict[str, Any]:
        session = self.get_session(session_id)
        # 未承認または却下の結果が残っている間は次方向へ進まない。
        pending = [
            item
            for item in session["results"]
            if item.get("approved") not in {1, True}
        ]
        # 自動の一括生成では承認を待たない。3D 入力には承認した参照だけを使う。
        if require_approval and pending:
            raise JobError("直前ビューが未承認のため、次の方向を生成できません。")
        done = {item["view_id"] for item in session["results"]}
        # 方向の指定があれば、生成済みでも作り直す。
        next_view = next(
            (
                view
                for view in session["plan"]
                if (view["view_id"] == view_id if view_id else view["view_id"] not in done)
            ),
            None,
        )
        if next_view is None:
            raise JobError(
                f"不明なビューです: {view_id}" if view_id else "すべてのビューが生成済みです。"
            )
        payload = dict(request)
        payload["view_id"] = next_view["view_id"]
        # セッションのキャラクターを生成へ引き継ぐ。
        if not str(payload.get("character_id") or "").strip() and session.get("character_id"):
            payload["character_id"] = session["character_id"]
        # 反対側の側面は、指定があればプロンプトではなく左右反転で作る。
        if payload.get("mirror_side") and next_view.get("mirror_of"):
            source = self._mirror_source(
                session, next_view["mirror_of"], payload.get("character_id")
            )
            generated = await self.generation.mirror_result(source)
        else:
            generated = await self._generate_view(session, next_view, payload)
        return self._record_view(session_id, next_view, generated)

    def _mirror_source(
        self,
        session: dict[str, Any],
        view_id: str,
        character_id: str | None,
    ) -> str:
        """反転元を返す。このセッションの結果を優先し、無ければ承認済み参照を使う。"""
        # 作り直した場合は、新しい方を反転する。却下した画像は使わない。
        for item in reversed(session["results"]):
            usable = item.get("approved") not in {0, False} and item.get("image_path")
            if item["view_id"] == view_id and usable:
                return str(item["image_path"])
        references = (
            self.characters.list_references(str(character_id)) if character_id else []
        )
        # left と left_side のような別名は、同じ方向として扱う。
        for item in references:
            same = VIEW_FILE_NAMES.get(str(item.get("view_id"))) == VIEW_FILE_NAMES[view_id]
            if item.get("approved") and same:
                return str(item["image_path"])
        raise JobError(
            "右側面は左側面を左右反転して作ります。先に「左側面」を生成してください。"
        )

    async def _generate_view(
        self,
        session: dict[str, Any],
        next_view: dict[str, Any],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """向きの指定を付けて、画像を生成する。"""
        approved_refs = [
            item["image_path"]
            for item in session["results"]
            if item.get("approved") and item.get("image_path")
        ]
        # 向きの指定は、切り捨てられないよう Composer が先頭へ入れる。
        payload["view_prompt"] = next_view.get("view_prompt") or (
            f"{next_view['camera_angle']}, {next_view['framing']}"
        )
        payload["view_negative"] = next_view.get("view_negative", "")
        provider_id = str(
            payload.get("provider_id") or self.generation.config.image.default_provider
        )
        capabilities = await self.generation.router.create(provider_id).get_capabilities()
        # 参照画像を受けられない Provider へは渡さない。
        if capabilities.get("reference_images"):
            payload["reference_images"] = approved_refs
        else:
            payload.pop("reference_images", None)
        return await self.generation.generate_now(payload)

    def _record_view(
        self,
        session_id: str,
        next_view: dict[str, Any],
        generated: dict[str, Any],
    ) -> dict[str, Any]:
        """作った画像を、そのビューの結果として残す。"""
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
        # 同じ結果の再承認は状態だけ揃える。
        self.db.execute(
            "UPDATE multiview_results SET approved = ? WHERE result_id = ?",
            (1 if approved else 0, result_id),
        )
        session = self.get_session(row["session_id"])
        if session.get("character_id") and row.get("image_path"):
            if approved:
                self.characters.add_reference(
                    session["character_id"],
                    row["image_path"],
                    view_id=row["view_id"],
                    approved=True,
                )
            else:
                # 却下したら、承認済み Reference としても使わない。
                self.characters.set_references_approved_by_path(
                    session["character_id"],
                    row["image_path"],
                    False,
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
        session = self.get_session(row["session_id"])
        if session.get("character_id") and row.get("image_path"):
            # 再生成前に、以前の承認済み Reference を無効化する。
            self.characters.set_references_approved_by_path(
                session["character_id"],
                row["image_path"],
                False,
            )
        self.db.execute(
            "DELETE FROM multiview_results WHERE result_id = ?",
            (result_id,),
        )
        return self.get_session(row["session_id"])
