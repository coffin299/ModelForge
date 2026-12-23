"""GPU 使用状況の取得と実行可否判定。"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from uuid import uuid4

from modelforge.errors import GpuError

# 同時実行を制御するモード。shared でもモデル常駐は 1 役割に制限する。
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
        # 実行中ジョブの所有者。release の取り違えを防ぐ。
        self._owner_token: str | None = None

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
        lines = completed.stdout.strip().splitlines()
        # 空出力や壊れた CSV は不明として扱う。
        if not lines:
            return GpuSnapshot(False, None, None, None, None, "parse_error")
        parts = [item.strip() for item in lines[0].split(",")]
        if len(parts) < 4:
            return GpuSnapshot(False, None, None, None, None, "parse_error")
        try:
            total_mb = int(float(parts[1]))
            used_mb = int(float(parts[2]))
            free_mb = int(float(parts[3]))
        except ValueError:
            # [N/A] などは数値化できないので不明にする。
            return GpuSnapshot(False, None, None, None, None, "parse_error")
        util = None
        # 使用率が取れた場合だけ整数化する。
        if len(parts) >= 5 and parts[4] not in {"", "[N/A]", "N/A"}:
            try:
                util = int(float(parts[4]))
            except ValueError:
                util = None
        return GpuSnapshot(
            True,
            parts[0],
            total_mb,
            used_mb,
            free_mb,
            "nvidia-smi",
            util,
        )

    def ensure_can_start(self, role: str, required_mb: int | None = None) -> GpuSnapshot:
        """処理開始前に排他と VRAM を確認する。"""
        snapshot = self.snapshot()
        # モードに関係なく、実行中の別役割があれば開始しない。
        if self._active_role not in {None, role}:
            raise GpuError(
                f"{self._active_role} 実行中のため {role} を開始できません。"
            )
        # 同じ役割でも、既に所有者がいれば二重開始を拒否する。
        if self._active_role == role and self._owner_token:
            raise GpuError(f"{role} は既に実行中です。")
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

    def acquire(self, role: str) -> str:
        """役割を実行中として記録し、所有者トークンを返す。"""
        # 既に別役割が動いていれば上書きしない。
        if self._active_role not in {None, role}:
            raise GpuError(
                f"{self._active_role} 実行中のため {role} を開始できません。"
            )
        # 同じ役割の二重 acquire も拒否する。
        if self._owner_token:
            raise GpuError(f"{role} は既に実行中です。")
        token = uuid4().hex
        self._active_role = role
        self._owner_token = token
        return token

    def release(self, role: str, token: str | None = None) -> None:
        """所有者だけが実行終了を記録できる。"""
        # 役割が違えば何もしない。実行中ジョブを誤って空けない。
        if self._active_role != role:
            return
        # トークン省略や不一致では解放しない。
        if not token or token != self._owner_token:
            raise GpuError("GPU 所有者トークンが一致しません。")
        self._active_role = None
        self._owner_token = None

    def is_owner(self, token: str | None) -> bool:
        """渡されたトークンが現在の所有者かを返す。"""
        # 実行中でなければ所有者確認は不要。
        if self._owner_token is None:
            return True
        return bool(token) and token == self._owner_token
