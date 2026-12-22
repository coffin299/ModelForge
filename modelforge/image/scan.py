"""ユーザー指定ディレクトリからモデルファイルを検出する。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modelforge.db.store import new_id
from modelforge.storage import MODEL_SUFFIXES, sha256_file


def scan_models(roots: list[Path], compute_hash: bool = False) -> list[dict[str, Any]]:
    """拡張子だけで検出し、アーキテクチャは unknown のままにする。"""
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() not in MODEL_SUFFIXES:
                continue
            resolved = str(path.resolve())
            if resolved in seen:
                continue
            seen.add(resolved)
            model_type = _guess_type_from_folder(path)
            found.append(
                {
                    "model_id": new_id("model"),
                    "name": path.stem,
                    "model_type": model_type,
                    "architecture": "unknown",
                    "file_path": resolved,
                    "file_size": path.stat().st_size,
                    "sha256": sha256_file(path) if compute_hash else None,
                    "base_model": "unknown",
                    "provider_compatibility": [],
                    "metadata_status": "unverified",
                }
            )
    return found


def _guess_type_from_folder(path: Path) -> str:
    """フォルダ名だけを弱いヒントにし、ファイル名では断定しない。"""
    parts = {part.lower() for part in path.parts}
    if "loras" in parts or "lora" in parts:
        return "lora"
    if "vae" in parts:
        return "vae"
    if "embeddings" in parts:
        return "embedding"
    if "controlnet" in parts:
        return "controlnet"
    if path.suffix.lower() == ".gguf":
        return "gguf"
    return "checkpoint"
