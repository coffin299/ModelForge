"""生成アセット（画像生成の結果）の一覧、除外、削除。"""

from __future__ import annotations

import json
from typing import Any

from modelforge.character.service import CharacterService
from modelforge.config import AppConfig
from modelforge.db.store import Database
from modelforge.errors import StorageError
from modelforge.storage import ALLOWED_IMAGE_SUFFIXES, resolve_user_path


class AssetService:
    """生成結果の画像を、一覧から隠したり削除したりする。"""

    def __init__(
        self,
        db: Database,
        config: AppConfig,
        characters: CharacterService,
    ) -> None:
        self.db = db
        self.config = config
        self.characters = characters

    def list_results(self, limit: int = 24, excluded: bool = False) -> list[dict[str, Any]]:
        """新しい順の一覧を返す。excluded なら除外した画像だけを返す。"""
        # 除外の目印は metadata に持つので、DB の列は増やさない。
        return self.db.query(
            """
            SELECT result_id, job_id, image_path, approved, created_at
            FROM generation_results
            WHERE COALESCE(json_extract(metadata_json, '$.excluded'), 0) = ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (1 if excluded else 0, max(1, min(limit, 100))),
        )

    def set_excluded(self, result_id: str, excluded: bool) -> dict[str, Any]:
        """一覧から除外する、または戻す。画像と参照はそのまま残す。"""
        row = self._get(result_id)
        metadata = json.loads(row["metadata_json"])
        # 他の生成情報は変えず、目印だけ書き換える。
        metadata["excluded"] = bool(excluded)
        self.db.execute(
            "UPDATE generation_results SET metadata_json = ? WHERE result_id = ?",
            (json.dumps(metadata, ensure_ascii=False), result_id),
        )
        return {"result_id": result_id, "excluded": bool(excluded)}

    def delete(self, result_id: str) -> dict[str, Any]:
        """画像ファイルと結果を削除し、その画像を使う参照を外す。"""
        row = self._get(result_id)
        # 許可ルート内の画像だけを消す。外のファイルには触らない。
        path = resolve_user_path(row["image_path"], self.config)
        if path.suffix.lower() not in ALLOWED_IMAGE_SUFFIXES:
            raise StorageError(f"画像ではないため削除しません: {path.name}")
        deleted_file = path.is_file()
        if deleted_file:
            try:
                # 先にファイルを消す。失敗したら DB は変えない。
                path.unlink()
            except OSError as exc:
                raise StorageError(f"画像を削除できません: {exc}") from exc
        # 消えた画像が 3D 入力や次の視点の参照に残らないようにする。
        removed = self.characters.unapprove_image(row["image_path"])
        self.db.execute(
            "UPDATE multiview_results SET image_path = NULL WHERE image_path = ?",
            (row["image_path"],),
        )
        # ジョブ履歴は残し、結果の行だけを消す。
        self.db.execute("DELETE FROM generation_results WHERE result_id = ?", (result_id,))
        return {
            "result_id": result_id,
            "deleted_file": deleted_file,
            "removed_references": removed,
        }

    def _get(self, result_id: str) -> dict[str, Any]:
        """結果の行を返す。無ければ失敗にする。"""
        row = self.db.query_one(
            "SELECT * FROM generation_results WHERE result_id = ?",
            (result_id,),
        )
        if row is None:
            raise StorageError(f"生成結果が見つかりません: {result_id}")
        return row
