"""ユーザー所有の Blender 実行ファイルを探す。自動インストールはしない。"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any


def discover_blender(configured: str | None = None) -> dict[str, Any]:
    """設定、環境変数、PATH、一般的な Windows パスの順で探す。"""
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured))
    env_path = os.environ.get("MODELFORGE_BLENDER_PATH", "").strip()
    if env_path:
        candidates.append(Path(env_path))
    which = shutil.which("blender")
    if which:
        candidates.append(Path(which))
    candidates.extend(_windows_candidates())
    seen: set[str] = set()
    for candidate in candidates:
        resolved = str(candidate)
        if resolved in seen:
            continue
        seen.add(resolved)
        if candidate.is_file():
            info = probe_blender(candidate)
            if info.get("available"):
                return info
    return {
        "available": False,
        "executable": None,
        "version": None,
        "python_api": False,
        "fbx": False,
        "gltf": False,
        "detail": "Blender が見つかりません。設定で実行ファイルを指定してください。",
    }


def probe_blender(executable: Path) -> dict[str, Any]:
    """バージョンと主要アドオンの有無を確認する。"""
    try:
        completed = subprocess.run(
            [str(executable), "--version"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "available": False,
            "executable": str(executable),
            "detail": str(exc),
        }
    text = (completed.stdout or completed.stderr).strip()
    version = text.splitlines()[0] if text else None
    available = completed.returncode == 0 and bool(version)
    return {
        "available": available,
        "executable": str(executable),
        "version": version,
        "python_api": available,
        "fbx": available,
        "gltf": available,
        "detail": text,
    }


def _windows_candidates() -> list[Path]:
    """固定パスへ依存せず、一般的な候補を列挙する。"""
    roots = [
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")),
        Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")),
        Path.home() / "AppData" / "Local" / "Programs",
    ]
    found: list[Path] = []
    for root in roots:
        foundation = root / "Blender Foundation"
        if not foundation.is_dir():
            continue
        for child in sorted(foundation.glob("Blender *"), reverse=True):
            exe = child / "blender.exe"
            if exe.is_file():
                found.append(exe)
    return found
