"""Character Profile、Identity Lock、Reference の管理。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from modelforge.config import AppConfig
from modelforge.db.store import Database, new_id, utc_now
from modelforge.errors import StorageError
from modelforge.storage import resolve_user_path, validate_image_file

# ロック可能な属性。根拠が無い値は保存しない。
LOCKABLE_FIELDS = (
    "hair_color",
    "hairstyle",
    "hair_length",
    "eye_color",
    "eye_shape",
    "body",
    "outfit",
    "accessories",
)


class CharacterService:
    """キャラクター情報を DB とファイルに分けて保存する。"""

    def __init__(self, db: Database, config: AppConfig) -> None:
        self.db = db
        self.config = config

    def create(self, name: str, profile: dict[str, Any] | None = None) -> dict[str, Any]:
        character_id = new_id("character")
        now = utc_now()
        payload = _empty_profile(character_id, name)
        if profile:
            payload.update(profile)
            payload["character_id"] = character_id
            payload["name"] = name
        self.db.execute(
            "INSERT INTO characters (character_id, name, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (character_id, name, now, now),
        )
        self.db.execute(
            "INSERT INTO character_profiles (character_id, profile_json, updated_at) VALUES (?, ?, ?)",
            (character_id, json.dumps(payload, ensure_ascii=False), now),
        )
        self.db.execute(
            "INSERT INTO character_identity_locks (character_id, locks_json, updated_at) VALUES (?, ?, ?)",
            (character_id, json.dumps({}, ensure_ascii=False), now),
        )
        character_dir = self.config.storage.characters / character_id
        character_dir.mkdir(parents=True, exist_ok=True)
        (character_dir / "profile.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return payload

    def list_characters(self) -> list[dict[str, Any]]:
        return self.db.query("SELECT * FROM characters ORDER BY created_at")

    def get(self, character_id: str) -> dict[str, Any]:
        row = self.db.query_one(
            "SELECT profile_json FROM character_profiles WHERE character_id = ?",
            (character_id,),
        )
        if row is None:
            raise StorageError(f"キャラクターが見つかりません: {character_id}")
        profile = json.loads(row["profile_json"])
        locks = self.get_locks(character_id)
        profile["identity_constraints"] = locks
        profile["reference_images"] = self.list_references(character_id)
        return profile

    def set_locks(self, character_id: str, locks: dict[str, Any]) -> dict[str, Any]:
        cleaned = {
            key: value
            for key, value in locks.items()
            if key in LOCKABLE_FIELDS and value not in (None, "", [], {})
        }
        self.db.execute(
            """
            UPDATE character_identity_locks
            SET locks_json = ?, updated_at = ?
            WHERE character_id = ?
            """,
            (json.dumps(cleaned, ensure_ascii=False), utc_now(), character_id),
        )
        return cleaned

    def get_locks(self, character_id: str) -> dict[str, Any]:
        row = self.db.query_one(
            "SELECT locks_json FROM character_identity_locks WHERE character_id = ?",
            (character_id,),
        )
        if row is None:
            return {}
        return json.loads(row["locks_json"])

    def save_lock_translations(
        self, character_id: str, english_locks: dict[str, Any]
    ) -> None:
        """強化で得た Lock の英訳を、翻訳元と組にして Profile へ残す。"""
        row = self.db.query_one(
            "SELECT profile_json FROM character_profiles WHERE character_id = ?",
            (character_id,),
        )
        # Profile が無いキャラクターには保存しない。
        if row is None:
            return
        profile = json.loads(row["profile_json"])
        # 翻訳が必要だった項目だけを覚える。
        profile["lock_translations"] = {
            key: {"source": value, "english": english_locks[key]}
            for key, value in self.get_locks(character_id).items()
            if english_locks.get(key, value) != value
        }
        self.db.execute(
            "UPDATE character_profiles SET profile_json = ?, updated_at = ? "
            "WHERE character_id = ?",
            (json.dumps(profile, ensure_ascii=False), utc_now(), character_id),
        )

    def get_english_locks(self, character_id: str) -> dict[str, Any]:
        """英訳がある Lock は英語で返す。Lock を書き換えた項目の訳は使わない。"""
        translations = self.get(character_id).get("lock_translations") or {}
        locks = self.get_locks(character_id)
        for key, value in locks.items():
            saved = translations.get(key) or {}
            # 翻訳元が今の値と同じ場合だけ置き換える。
            if saved.get("source") == value:
                locks[key] = saved["english"]
        return locks

    def add_reference(
        self,
        character_id: str,
        image_path: str,
        view_id: str | None = None,
        approved: bool = False,
        replace_view_ids: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        self.get(character_id)
        path = resolve_user_path(image_path, self.config)
        validate_image_file(path)
        # 検証を通ってから、同じ方向の以前の承認を外す。行と画像は残す。
        if replace_view_ids:
            for item in self.list_references(character_id):
                if item.get("approved") and item.get("view_id") in replace_view_ids:
                    self.set_reference_approved(item["reference_id"], False)
        existing = self.db.query_one(
            """
            SELECT * FROM character_references
            WHERE character_id = ? AND image_path = ? AND IFNULL(view_id, '') = IFNULL(?, '')
            """,
            (character_id, str(path), view_id),
        )
        # 同じ画像の再承認は新規行を増やさず、承認状態だけ更新する。
        if existing:
            return self.set_reference_approved(
                existing["reference_id"],
                approved,
            )
        reference_id = new_id("ref")
        self.db.execute(
            """
            INSERT INTO character_references (
                reference_id, character_id, image_path, view_id, approved, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                reference_id,
                character_id,
                str(path),
                view_id,
                1 if approved else 0,
                utc_now(),
            ),
        )
        return {
            "reference_id": reference_id,
            "image_path": str(path),
            "view_id": view_id,
            "approved": approved,
        }

    def set_reference_approved(self, reference_id: str, approved: bool) -> dict[str, Any]:
        """既存 Reference の承認状態を更新する。"""
        row = self.db.query_one(
            "SELECT * FROM character_references WHERE reference_id = ?",
            (reference_id,),
        )
        if row is None:
            raise StorageError(f"Reference が見つかりません: {reference_id}")
        self.db.execute(
            "UPDATE character_references SET approved = ? WHERE reference_id = ?",
            (1 if approved else 0, reference_id),
        )
        row["approved"] = 1 if approved else 0
        return row

    def set_references_approved_by_path(
        self,
        character_id: str,
        image_path: str,
        approved: bool,
        view_id: str | None = None,
    ) -> int:
        """画像パスに一致する Reference の承認状態をまとめて更新する。"""
        rows = self.list_references(character_id)
        updated = 0
        target = str(Path(image_path).resolve()) if image_path else ""
        for item in rows:
            same_path = str(Path(item["image_path"]).resolve()) == target
            same_view = view_id is None or str(item.get("view_id") or "") == str(view_id)
            # 対象の参照だけ承認フラグを切り替える。
            if same_path and same_view:
                self.set_reference_approved(item["reference_id"], approved)
                updated += 1
        return updated

    def unapprove_image(self, image_path: str) -> int:
        """全キャラクターで、この画像を使う承認済み Reference を外す。"""
        target = Path(image_path).resolve()
        removed = 0
        for item in self.db.query("SELECT * FROM character_references WHERE approved = 1"):
            # 保存時の表記が違っても、同じファイルなら対象にする。
            if Path(item["image_path"]).resolve() == target:
                self.set_reference_approved(item["reference_id"], False)
                removed += 1
        return removed

    def list_references(self, character_id: str) -> list[dict[str, Any]]:
        return self.db.query(
            "SELECT * FROM character_references WHERE character_id = ? ORDER BY created_at",
            (character_id,),
        )

    def bind_lora(self, character_id: str, lora_id: str, weight: float = 1.0) -> dict[str, Any]:
        binding_id = new_id("bind")
        self.db.execute(
            """
            INSERT INTO lora_bindings (binding_id, character_id, lora_id, weight, enabled)
            VALUES (?, ?, ?, ?, ?)
            """,
            (binding_id, character_id, lora_id, weight, 1),
        )
        return {
            "binding_id": binding_id,
            "character_id": character_id,
            "lora_id": lora_id,
            "weight": weight,
        }

    def analyze_references(self, character_id: str) -> dict[str, Any]:
        """視覚モデルが無い間は属性を確定しない。"""
        refs = self.list_references(character_id)
        return {
            "character_id": character_id,
            "reference_count": len(refs),
            "appearance": {},
            "metadata_status": "unverified",
            "warnings": [
                "画像解析モデルが未接続のため、参照画像から属性を確定していません。"
            ],
        }


def _empty_profile(character_id: str, name: str) -> dict[str, Any]:
    now = utc_now()
    return {
        "character_id": character_id,
        "name": name,
        "identity": {},
        "appearance": {
            "hair": {},
            "eyes": {},
            "body": {},
            "outfit": {},
            "accessories": [],
        },
        "identity_constraints": [],
        "reference_images": [],
        "lora_bindings": [],
        "created_at": now,
        "updated_at": now,
    }
