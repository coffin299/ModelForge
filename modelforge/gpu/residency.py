"""VRAM が少ない環境向けに、モデルを順にロードして使用後 eject する。"""

from __future__ import annotations

import asyncio
from typing import Any

from modelforge.errors import GpuError
from modelforge.gpu.manager import GpuResourceManager, GpuSnapshot


class ModelResidencyController:
    """同時に載せるモデルを 1 役割に制限し、使用後に VRAM から外す。"""

    def __init__(
        self,
        gpu: GpuResourceManager,
        eject_after_use: bool = True,
        settle_ms: int = 500,
    ) -> None:
        # GPU 使用量の確認は既存マネージャへ委譲する。
        self.gpu = gpu
        # 使用後に eject するかどうか。低 VRAM 向けの既定は True。
        self.eject_after_use = eject_after_use
        # eject 直後は nvidia-smi の空き容量反映が遅れることがある。
        self.settle_ms = max(0, int(settle_ms))
        # 役割ごとの常駐 Provider。次工程の前に unload する。
        self._residents: dict[str, Any] = {}
        # 記録が無くても unload できるよう、役割ごとの生成関数を持つ。
        self._factories: dict[str, Any] = {}
        # 最後に使った Provider ID。次の eject で同じ接続先を外す。
        self.last_provider_ids: dict[str, str] = {}
        # 直近の eject 結果。UI とテストで確認する。
        self.last_events: list[dict[str, Any]] = []
        # prepare から finish までを直列化する。
        self._lock = asyncio.Lock()
        # このジョブ専用の eject 方針。既定値は上書きしない。
        self._job_eject_after_use: bool | None = None
        # Eject 失敗後は手動回復まで新規ロードを止める。
        self._halted = False
        self._halt_reason: str | None = None

    def register_backend(self, role: str, factory: Any) -> None:
        """記録が無い場合でも eject できるバックエンドを登録する。"""
        # 起動時点で既に載っている外部サーバを外すために使う。
        self._factories[role] = factory

    def remember(self, role: str, provider: Any) -> None:
        """ロード済み Provider を記録する。"""
        # 同じ役割の前回分を上書きする。
        self._residents[role] = provider

    async def adopt(self, role: str, provider: Any) -> None:
        """新しい Provider を常駐させる。旧 Provider は先に外す。"""
        previous = self._residents.get(role)
        # 別インスタンスが残っていれば忘却せず eject する。
        if previous is not None and previous is not provider:
            await self._unload(role, previous)
        # これから使う Provider を記録する。
        self.remember(role, provider)

    def loaded_roles(self) -> list[str]:
        """記録上ロード中の役割を返す。"""
        # 表示を安定させるため名前順にする。
        return sorted(self._residents)

    def status(self) -> dict[str, Any]:
        """UI 向けの常駐状態を返す。"""
        snapshot = self.gpu.snapshot()
        return {
            "gpu": snapshot.__dict__,
            "mode": self.gpu.mode,
            "active_role": self.gpu.active_role,
            "eject_after_use": self.eject_after_use,
            "loaded_roles": self.loaded_roles(),
            "halted": self._halted,
            "halt_reason": self._halt_reason,
            "last_events": list(self.last_events),
        }

    async def prepare(
        self,
        role: str,
        required_mb: int | None = None,
        eject_after_use: bool | None = None,
    ) -> GpuSnapshot:
        """次のモデルを載せる前に、他役割を eject して VRAM を空ける。"""
        await self._lock.acquire()
        try:
            # 停止中は手動 eject 成功まで新規ロードしない。
            if self._halted:
                raise GpuError(
                    self._halt_reason
                    or "Eject 失敗のため Scheduler を停止しています。"
                )
            # 実行中の別役割があれば、eject より先に拒否する。
            if self.gpu.active_role not in {None, role}:
                raise GpuError(
                    f"{self.gpu.active_role} 実行中のため {role} を開始できません。"
                )
            # このジョブだけの方針を覚え、全体設定は変えない。
            self._job_eject_after_use = (
                self.eject_after_use
                if eject_after_use is None
                else bool(eject_after_use)
            )
            # 先に別役割のモデルを外す。
            await self.eject_except(role)
            try:
                # 空き VRAM と排他を確認する。
                snapshot = self.gpu.ensure_can_start(role, required_mb=required_mb)
            except GpuError:
                # まだ足りなければ全 eject して再計測する。
                await self.eject_all(keep_lock=True)
                # 解放が nvidia-smi に出るまで少し待つ。
                await self._settle()
                snapshot = self.gpu.ensure_can_start(role, required_mb=required_mb)
            # 必要量がある場合は eject 後の実測でも確認する。
            if required_mb is not None and snapshot.free_mb is not None:
                if snapshot.free_mb < required_mb:
                    raise GpuError(
                        f"VRAM 不足の可能性があります: free={snapshot.free_mb}MB "
                        f"required={required_mb}MB"
                    )
            return snapshot
        except Exception:
            # 開始できなかった場合はロックを戻す。
            if self._lock.locked():
                self._lock.release()
            raise

    async def finish(
        self,
        role: str,
        provider: Any | None = None,
        eject_after_use: bool | None = None,
    ) -> dict[str, Any] | None:
        """使用後にモデルを eject する。"""
        try:
            # 明示 Provider が無ければ記録済みを使う。
            target = provider if provider is not None else self._residents.get(role)
            result = None
            should_eject = (
                self._job_eject_after_use
                if eject_after_use is None
                else bool(eject_after_use)
            )
            if should_eject is None:
                should_eject = self.eject_after_use
            # 低 VRAM 方針では使い終わったモデルを残さない。
            if should_eject and target is not None:
                # unload して記録から外す。失敗時は例外になる。
                result = await self._unload(role, target)
                await self._settle()
                result["snapshot"] = self.gpu.snapshot().__dict__
            elif target is not None:
                # eject しない場合は次工程まで常駐として残す。
                self.remember(role, target)
            return result
        finally:
            self._job_eject_after_use = None
            # prepare で取ったロックをここで返す。
            if self._lock.locked():
                self._lock.release()

    async def eject_except(self, keep_role: str) -> list[dict[str, Any]]:
        """指定役割以外を eject する。"""
        events: list[dict[str, Any]] = []
        # 辞書を回しながら消すのでコピーして走査する。
        for role, provider in list(self._residents.items()):
            # これから使う役割は残す。
            if role == keep_role:
                continue
            # 他役割は VRAM を空ける。
            events.append(await self._unload(role, provider))
        # 記録に無くても、登録済みバックエンドへ unload を依頼する。
        events.extend(await self._eject_factories(keep_role))
        return events

    async def eject_all(self, keep_lock: bool = False) -> list[dict[str, Any]]:
        """記録済みモデルをすべて eject する。"""
        acquired_here = False
        if not keep_lock and not self._lock.locked():
            await self._lock.acquire()
            acquired_here = True
        try:
            events: list[dict[str, Any]] = []
            # 全役割を順に外す。
            for role, provider in list(self._residents.items()):
                events.append(await self._unload(role, provider))
            # 起動前から載っている外部モデルも外せるようにする。
            events.extend(await self._eject_factories(None))
            # 手動 eject の後も空き容量の反映を待つ。
            await self._settle()
            failed = [item for item in events if not item.get("ejected")]
            # すべて成功したときだけ停止状態を解除する。
            if not failed:
                self._halted = False
                self._halt_reason = None
            return events
        finally:
            if acquired_here and self._lock.locked():
                self._lock.release()

    async def _eject_factories(self, keep_role: str | None) -> list[dict[str, Any]]:
        """登録済みバックエンドを生成して unload する。"""
        events: list[dict[str, Any]] = []
        for role, factory in self._factories.items():
            # これから使う役割は再ロードできるように残す。
            if keep_role is not None and role == keep_role:
                continue
            try:
                provider = factory()
            except Exception as exc:
                self._halt(f"{role} の eject 準備に失敗しました: {exc}")
                raise GpuError(self._halt_reason or str(exc)) from exc
            events.append(await self._unload(role, provider))
        return events

    async def _unload(self, role: str, provider: Any) -> dict[str, Any]:
        """1 役割の unload を呼び、失敗したら次ロードを止める。"""
        try:
            # unload 未実装は成功扱いにしない。
            if hasattr(provider, "unload_model"):
                unloaded = await provider.unload_model()
                result = dict(unloaded or {})
            else:
                result = {
                    "ejected": False,
                    "detail": "unload_model がありません。",
                }
        except Exception as exc:
            result = {"ejected": False, "warning": str(exc)}
        # どの役割を外したかを後から追えるようにする。
        result["role"] = role
        self.last_events.append(result)
        # 履歴は直近だけ残す。
        self.last_events = self.last_events[-20:]
        if not result.get("ejected"):
            # 失敗時は常駐記録を残し、Scheduler を止める。
            self.remember(role, provider)
            self._halt(
                result.get("warning")
                or result.get("detail")
                or f"{role} の Eject に失敗しました。"
            )
            raise GpuError(self._halt_reason or "Eject に失敗しました。")
        # 成功した役割だけ記録から外す。
        self._residents.pop(role, None)
        return result

    def _halt(self, reason: str) -> None:
        """Eject 失敗後の新規ロードを止める。"""
        self._halted = True
        self._halt_reason = reason

    async def _settle(self) -> None:
        """VRAM 解放の反映待ち。テストでは 0 にできる。"""
        # 待機不要ならすぐ戻る。
        if self.settle_ms <= 0:
            return
        # ミリ秒指定を秒へ直して待つ。
        await asyncio.sleep(self.settle_ms / 1000)
