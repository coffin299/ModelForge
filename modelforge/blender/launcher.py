"""Blender をシェル連結なしで起動する。"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from modelforge.errors import BlenderError
from modelforge.procutil import register_owned_process


def run_blender_script(
    executable: str,
    script: Path,
    payload: dict[str, Any],
    blend_path: Path | None = None,
    gui: bool = False,
    timeout_seconds: int = 180,
) -> dict[str, Any]:
    """バックグラウンドまたは GUI で専用スクリプトを実行する。"""
    if not Path(executable).is_file():
        raise BlenderError(f"Blender 実行ファイルがありません: {executable}")
    if not script.is_file():
        raise BlenderError(f"Blender スクリプトがありません: {script}")
    payload_path = script.parent / f".payload_{payload.get('job_id', 'run')}.json"
    payload_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    command = [executable]
    if not gui:
        command.append("--background")
    if blend_path is not None:
        command.append(str(blend_path))
    command.extend(["--python", str(script), "--", str(payload_path)])
    try:
        if gui:
            process = subprocess.Popen(command)
            # GUI 起動の子も、後から waitpid で横取りされないよう登録する。
            register_owned_process(process)
            return {
                "started": True,
                "pid": process.pid,
                "command": command[:1],
            }
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise BlenderError(str(exc)) from exc
    finally:
        if payload_path.is_file() and not gui:
            payload_path.unlink()
    if completed.returncode != 0:
        raise BlenderError(
            "Blender 処理に失敗しました: "
            + (completed.stderr or completed.stdout).strip()
        )
    payload = {
        "started": True,
        "returncode": completed.returncode,
        "detail": (completed.stdout or "").strip(),
    }
    # スクリプトが JSON を出した場合は呼び出し側が統計として使えるようにする。
    for line in reversed((completed.stdout or "").splitlines()):
        text = line.strip()
        if text.startswith("{") and text.endswith("}"):
            try:
                payload["json"] = json.loads(text)
            except json.JSONDecodeError:
                payload["json"] = None
            break
    return payload
