"""LoRA Library、Stack、互換性警告。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from modelforge.config import AppConfig
from modelforge.db.store import Database, new_id
from modelforge.errors import ProviderError, StorageError
from modelforge.image.scan import scan_models
from modelforge.storage import resolve_user_path, sha256_file


class LoraService:
    """LoRA の登録と生成時適用情報を管理する。"""

    def __init__(self, db: Database, config: AppConfig) -> None:
        self.db = db
        self.config = config

    def scan(self) -> list[dict[str, Any]]:
        found = scan_models([self.config.storage.loras], compute_hash=True)
        registered = []
        for item in found:
            registered.append(self.register(item["file_path"], name=item["name"]))
        return registered

    def register(
        self,
        file_path: str,
        name: str | None = None,
        trigger_words: list[str] | None = None,
        weight: float = 1.0,
    ) -> dict[str, Any]:
        path = resolve_user_path(file_path, self.config)
        if not path.is_file():
            raise StorageError(f"LoRA ファイルが見つかりません: {path}")
        lora_id = new_id("lora")
        record = {
            "lora_id": lora_id,
            "name": name or path.stem,
            "file_path": str(path),
            "sha256": sha256_file(path),
            "base_model": "unknown",
            "architecture": "unknown",
            "trigger_words": trigger_words or [],
            "license": {"identifier": "unknown"},
            "source": None,
            "default_weight": weight,
            "metadata_status": "unverified",
        }
        self.db.execute(
            """
            INSERT INTO loras (
                lora_id, name, file_path, sha256, base_model, architecture,
                trigger_words_json, license_json, source, default_weight, metadata_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["lora_id"],
                record["name"],
                record["file_path"],
                record["sha256"],
                record["base_model"],
                record["architecture"],
                json.dumps(record["trigger_words"], ensure_ascii=False),
                json.dumps(record["license"], ensure_ascii=False),
                record["source"],
                record["default_weight"],
                record["metadata_status"],
            ),
        )
        return record

    def list_loras(self) -> list[dict[str, Any]]:
        rows = self.db.query("SELECT * FROM loras ORDER BY name")
        for row in rows:
            row["trigger_words"] = json.loads(row.pop("trigger_words_json"))
            row["license"] = json.loads(row.pop("license_json"))
        return rows

    def get(self, lora_id: str) -> dict[str, Any]:
        row = self.db.query_one("SELECT * FROM loras WHERE lora_id = ?", (lora_id,))
        if row is None:
            raise StorageError(f"LoRA が見つかりません: {lora_id}")
        row["trigger_words"] = json.loads(row.pop("trigger_words_json"))
        row["license"] = json.loads(row.pop("license_json"))
        return row

    def compatibility(
        self,
        lora_id: str,
        checkpoint_architecture: str = "unknown",
    ) -> dict[str, Any]:
        lora = self.get(lora_id)
        status = "unknown"
        warning = None
        if (
            lora["architecture"] != "unknown"
            and checkpoint_architecture != "unknown"
            and lora["architecture"] != checkpoint_architecture
        ):
            status = "incompatible"
            warning = "LoRA と Checkpoint のアーキテクチャが一致しません。"
        elif lora["architecture"] == "unknown" or checkpoint_architecture == "unknown":
            warning = "互換性が未確認です。ファイル名だけでは断定しません。"
        else:
            status = "compatible"
        return {
            "lora_id": lora_id,
            "status": status,
            "warning": warning,
        }

    def prepare_stack(
        self,
        stack: list[dict[str, Any]],
        provider_capabilities: dict[str, Any],
    ) -> dict[str, Any]:
        if stack and not provider_capabilities.get("lora"):
            raise ProviderError(
                "選択中の Provider は LoRA 適用に対応していません。"
            )
        prepared = []
        trigger_words: list[str] = []
        warnings: list[str] = []
        for item in stack:
            if not item.get("enabled", True):
                continue
            lora = self.get(str(item["lora_id"]))
            if not Path(lora["file_path"]).is_file():
                raise ProviderError(f"LoRA ファイルがありません: {lora['file_path']}")
            weight = float(item.get("weight", lora["default_weight"]))
            words = item.get("trigger_words") or lora["trigger_words"]
            if item.get("use_trigger_words", True):
                for word in words:
                    if word not in trigger_words:
                        trigger_words.append(word)
            compat = self.compatibility(lora["lora_id"])
            if compat["warning"]:
                warnings.append(compat["warning"])
            prepared.append(
                {
                    "lora_id": lora["lora_id"],
                    "path": lora["file_path"],
                    "weight": weight,
                    "name": lora["name"],
                }
            )
        return {
            "lora_stack": prepared,
            "trigger_words": trigger_words,
            "warnings": warnings,
        }
