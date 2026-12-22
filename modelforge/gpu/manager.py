"""GPU 使用状況の取得と実行可否判定。"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass

from modelforge.errors import GpuError

# 同時実行を制御するモード。
GPU_MODES = {"gpu_priority", "llm_priority", "sequential", "shared"}


@dataclass(frozen=True)
class GpuSnapshot:
    """取得できた範囲の GPU 状態。不明値は None。"""

    available: bool
    name: str | None
    total_mb: int | None
    used_mb: int | None
    free_mb: int | None
    source: str
    util_percent: int | None = None


class GpuResourceManager:
    """nvidia-smi が使える場合だけ実測し、それ以外は unknown とする。"""

    def __init__(self, mode: str = "sequential", allow_unknown: bool = True) -> None:
        # 未知モードは sequential に倒す。
        self.mode = mode if mode in GPU_MODES else "sequential"
        self.allow_unknown = allow_unknown
        self._active_role: str | None = None

    @property
    def active_role(self) -> str | None:
        """現在 GPU を使っている役割を返す。"""
        # 実行中でなければ None。
        return self._active_role

    def snapshot(self) -> GpuSnapshot:
        """現在の GPU 状態を返す。他アプリの使用量は完全には分からない。"""
        if shutil.which("nvidia-smi") is None:
            return GpuSnapshot(False, None, None, None, None, "unavailable")
        try:
            completed = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            return GpuSnapshot(False, None, None, None, None, "error")
        line = completed.stdout.strip().splitlines()[0]
        parts = [item.strip() for item in line.split(",")]
        if len(parts) < 4:
            return GpuSnapshot(False, None, None, None, None, "parse_error")
        util = None
        # 使用率が取れた場合だけ整数化する。
        if len(parts) >= 5 and parts[4] not in {"", "[N/A]", "N/A"}:
            util = int(float(parts[4]))
        return GpuSnapshot(
            True,
            parts[0],
            int(float(parts[1])),
            int(float(parts[2])),
            int(float(parts[3])),
            "nvidia-smi",
            util,
        )

    def ensure_can_start(self, role: str, required_mb: int | None = None) -> GpuSnapshot:
        """処理開始前に排他と VRAM を確認する。"""
        snapshot = self.snapshot()
        # Sequential では別役割の処理が動いていれば開始しない。
        if self.mode == "sequential" and self._active_role not in {None, role}:
            raise GpuError(
                f"{self._active_role} 実行中のため {role} を開始できません。"
            )
        if self.mode == "gpu_priority" and role == "llm" and self._active_role == "image":
            raise GpuError("画像生成優先モードのため LLM を開始できません。")
        if self.mode == "llm_priority" and role == "image" and self._active_role == "llm":
            raise GpuError("LLM 優先モードのため画像生成を開始できません。")
        if snapshot.free_mb is None:
            # 使用量が取れない環境では不明として扱い、設定で開始可否を決める。
            if not self.allow_unknown:
                raise GpuError("GPU 使用量が不明なため処理を開始できません。")
            return snapshot
        if required_mb is not None and snapshot.free_mb < required_mb:
            raise GpuError(
                f"VRAM 不足の可能性があります: free={snapshot.free_mb}MB "
                f"required={required_mb}MB"
            )
        return snapshot

    def acquire(self, role: str) -> None:
        """役割を実行中として記録する。"""
        self._active_role = role

    def release(self, role: str) -> None:
        """役割の実行終了を記録する。"""
        if self._active_role == role:
            self._active_role = None
