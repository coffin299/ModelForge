"""ユーザー指定ディレクトリからモデルファイルを検出する。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from modelforge.db.store import new_id
from modelforge.storage import MODEL_SUFFIXES, sha256_file

# SD 1.5 / SDXL の単一ファイル Checkpoint が必ず持つ UNet のキー接頭辞。
_UNET_PREFIX = "model.diffusion_model."
# 壊れたファイルで大量に読まないための、safetensors ヘッダの上限。
_MAX_HEADER_BYTES = 32 * 1024 * 1024


def scan_models(roots: list[Path], compute_hash: bool = False) -> list[dict[str, Any]]:
    """拡張子だけで検出し、アーキテクチャは unknown のままにする。"""
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for root in roots:
        if not root.exists():
            continue
        root_resolved = root.resolve()
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() not in MODEL_SUFFIXES:
                continue
            resolved_path = path.resolve()
            # シンボリックリンクで許可ルート外へ出たファイルは数えない。
            if resolved_path != root_resolved and root_resolved not in resolved_path.parents:
                continue
            resolved = str(resolved_path)
            if resolved in seen:
                continue
            seen.add(resolved)
            model_type = _guess_type_from_folder(path)
            # 3D モデルなどは Checkpoint の候補に混ぜない。
            if model_type == "checkpoint" and lacks_diffusion_weights(resolved_path):
                model_type = "other"
            found.append(
                {
                    "model_id": new_id("model"),
                    "name": path.stem,
                    "model_type": model_type,
                    "architecture": "unknown",
                    "file_path": resolved,
                    "file_size": resolved_path.stat().st_size,
                    "sha256": sha256_file(resolved_path) if compute_hash else None,
                    "base_model": "unknown",
                    "provider_compatibility": [],
                    "metadata_status": "unverified",
                }
            )
    return found


def lacks_diffusion_weights(path: Path) -> bool:
    """SD 系の Checkpoint ではないと断定できるときだけ True を返す。"""
    # ヘッダだけでキーを読めるのは safetensors に限る。
    if path.suffix.lower() != ".safetensors":
        return False
    try:
        with path.open("rb") as handle:
            # 先頭 8 バイトが JSON ヘッダの長さ。
            size = int.from_bytes(handle.read(8), "little")
            # 長さがおかしいファイルは判定しない。
            if not 0 < size <= _MAX_HEADER_BYTES:
                return False
            header = json.loads(handle.read(size))
    except (OSError, ValueError):
        # 読めないファイルは断定せず、従来どおり扱う。
        return False
    if not isinstance(header, dict):
        return False
    # メタ情報を除いたテンソル名だけを調べる。
    names = [name for name in header if name != "__metadata__"]
    return bool(names) and not any(name.startswith(_UNET_PREFIX) for name in names)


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
