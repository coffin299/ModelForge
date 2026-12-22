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

    def add_reference(
        self,
        character_id: str,
        image_path: str,
        view_id: str | None = None,
        approved: bool = False,
    ) -> dict[str, Any]:
        path = resolve_user_path(image_path, self.config)
        validate_image_file(path)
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
