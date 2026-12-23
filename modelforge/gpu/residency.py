"""VRAM が少ない環境向けに、モデルを順にロードして使用後 eject する。"""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

from modelforge.errors import GpuError
from modelforge.gpu.manager import GpuResourceManager, GpuSnapshot


class ModelResidencyController:
    """同時に載せるモデルを 1 役割に制限し、使用後に VRAM から外す。"""

    def __init__(
        self,
        gpu: GpuResourceManager,
        eject_after_use: bool = True,
        settle_ms: int = 500,
        required_free_mb: dict[str, int | None] | None = None,
    ) -> None:
        # GPU 使用量の確認は既存マネージャへ委譲する。
        self.gpu = gpu
        # 使用後に eject するかどうか。低 VRAM 向けの既定は True。
        self.eject_after_use = eject_after_use
        # eject 直後は nvidia-smi の空き容量反映が遅れることがある。
        self.settle_ms = max(0, int(settle_ms))
        # 役割ごとの開始時空き VRAM 下限。モデル要件ではなく Scheduler の床。
        self.required_free_mb = dict(required_free_mb or {})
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
        # finish / 実行中ジョブの所有者。手動 eject が実行中モデルを外さないために使う。
        self._owner_token: str | None = None
        # ロード後の使用量。Worker 終了後でも解放判定に使う。
        self._loaded_used_mb: dict[str, int | None] = {}
        # 成功 eject 済みの役割。fresh Provider への再 unload を避ける。
        self._ejected_roles: set[str] = set()
        # prepare 成功後、対応する finish が来るまで True。
        self._finish_pending = False
        # 直前に finish した役割と Provider。二重 finish を冪等にする。
        self._last_finish_key: tuple[str, int | None] | None = None
        self._last_finish_result: dict[str, Any] | None = None
        # prepare ごとに増やし、遅れた finish が次ジョブのロックを返さないようにする。
        self._finish_serial = 0
        # ずれた二重 finish を直列化する。
        self._finish_gate = asyncio.Lock()
        # halt 時点の使用量。手動 eject 回復時の再検証に使う。
        self._halt_used_mb: int | None = None

    def register_backend(self, role: str, factory: Any) -> None:
        """記録が無い場合でも eject できるバックエンドを登録する。"""
        # 起動時点で既に載っている外部サーバを外すために使う。
        self._factories[role] = factory

    def remember(self, role: str, provider: Any) -> None:
        """ロード済み Provider を記録する。"""
        previous = self._residents.get(role)
        # 別インスタンスの上書き忘却を防ぎ、切替は adopt に任せる。
        if previous is not None and previous is not provider:
            raise GpuError("常駐 Provider の切替は adopt を使ってください。")
        # 同じ役割の記録を更新する。
        self._residents[role] = provider
        # 再び使う役割は eject 済み扱いを外す。
        self._ejected_roles.discard(role)

    async def adopt(self, role: str, provider: Any) -> None:
        """新しい Provider を常駐させる。旧 Provider は先に外す。"""
        previous = self._residents.get(role)
        # 別インスタンスが残っていれば忘却せず eject する。
        if previous is not None and previous is not provider:
            await self._unload(role, previous)
        # これから使う Provider を記録する。
        self.remember(role, provider)
        # ロード直後の使用量を残す。
        self.note_usage(role)

    def note_usage(self, role: str) -> None:
        """役割の VRAM 使用量ピークを更新する。"""
        used = self.gpu.snapshot().used_mb
        # 実測できない環境では記録しない。
        if used is None:
            return
        previous = self._loaded_used_mb.get(role)
        # 生成中に増えた使用量もピークとして残す。
        if previous is None or used > previous:
            self._loaded_used_mb[role] = used

    def bind_owner(self, token: str | None) -> None:
        """現在の GPU 所有者トークンを覚える。"""
        # finish と手動 eject の権限確認に使う。
        self._owner_token = token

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

    def _resolve_required_mb(self, role: str, required_mb: int | None) -> int | None:
        """呼び出し指定が無ければ役割ごとの下限を使う。"""
        # 明示値があればそれを優先する。
        if required_mb is not None:
            return required_mb
        # 未設定なら VRAM 下限を課さない。
        return self.required_free_mb.get(role)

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
            # 指定が無ければ役割の既定下限を使う。
            needed = self._resolve_required_mb(role, required_mb)
            # 先に別役割のモデルを外す。
            await self.eject_except(role)
            # 同役割でも Provider が変わる場合は、ロード前に旧モデルを外す。
            await self.eject_role_if_switching(role)
            try:
                # 空き VRAM と排他を確認する。
                snapshot = self.gpu.ensure_can_start(role, required_mb=needed)
            except GpuError:
                # まだ足りなければ全 eject して再計測する。
                await self.eject_all(keep_lock=True)
                # 解放が nvidia-smi に出るまで少し待つ。
                await self._settle()
                snapshot = self.gpu.ensure_can_start(role, required_mb=needed)
            # 必要量がある場合は eject 後の実測でも確認する。
            if needed is not None and snapshot.free_mb is not None:
                if snapshot.free_mb < needed:
                    raise GpuError(
                        f"VRAM 不足の可能性があります: free={snapshot.free_mb}MB "
                        f"required={needed}MB"
                    )
            # この prepare に対応する finish を待つ。
            self._finish_pending = True
            # 前回 finish の遅延完了と区別する。
            self._finish_serial += 1
            # bind 前の隙間で旧 finish がロックを奪わないよう仮トークンを置く。
            self._owner_token = f"pending-{uuid4().hex}"
            return snapshot
        except Exception:
            # 開始できなかった場合はロックを戻す。
            self._finish_pending = False
            self._owner_token = None
            if self._lock.locked():
                self._lock.release()
            raise

    async def finish(
        self,
        role: str,
        provider: Any | None = None,
        eject_after_use: bool | None = None,
        owner_token: str | None = None,
    ) -> dict[str, Any] | None:
        """使用後にモデルを eject する。所有者以外は呼ばない。"""
        finish_key = (role, None if provider is None else id(provider))
        finish_serial = self._finish_serial
        finish_owner = self._owner_token
        # ずれた二重 finish が同時に unload / 解放しないよう直列化する。
        async with self._finish_gate:
            # 次ジョブ開始後の遅延 finish は常駐もロックも触らない。
            if self._finish_serial != finish_serial:
                if (
                    not self._finish_pending
                    and self._last_finish_key == finish_key
                    and self._last_finish_result is not None
                ):
                    return dict(self._last_finish_result)
                raise GpuError("遅延した finish は次ジョブのロックを返しません。")
            # 所有者がいる場合、非所有者の finish は拒否する。
            if self._owner_token is not None and owner_token != self._owner_token:
                raise GpuError("GPU 所有者トークンが一致しません。")
            # 同じ Provider への直後の二重 finish は再 unload しない。
            if (
                not self._finish_pending
                and self._last_finish_key == finish_key
                and self._last_finish_result is not None
            ):
                return dict(self._last_finish_result)
            # 対応する prepare が無い finish は unload だけ行い、ロックは触らない。
            pending = self._finish_pending
            # この finish がロックを返してよいかを先に決める。
            owns_lock = pending and self._lock.locked() and (
                self._owner_token is None or owner_token == self._owner_token
            )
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
                    result["snapshot"] = self.gpu.snapshot().__dict__
                elif target is not None:
                    # eject しない場合は次工程まで常駐として残す。
                    self.remember(role, target)
                # 直後の二重 finish が同じ結果を返せるよう残す。
                self._last_finish_key = finish_key
                self._last_finish_result = None if result is None else dict(result)
                return result
            finally:
                # このジョブの所有者だけが方針とロックを戻す。
                if (
                    owns_lock
                    and self._finish_pending
                    and self._finish_serial == finish_serial
                    and self._owner_token == finish_owner
                ):
                    self._job_eject_after_use = None
                    self._owner_token = None
                    self._finish_pending = False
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

    async def eject_role_if_switching(self, role: str) -> None:
        """同役割の旧 Provider が残っていれば、次ロード前に外す。"""
        previous_id = self.last_provider_ids.get(f"{role}:previous")
        current_id = self.last_provider_ids.get(role)
        resident = self._residents.get(role)
        # Provider が変わっていない、または常駐が無ければ何もしない。
        if resident is None or not previous_id or previous_id == current_id:
            return
        await self._unload(role, resident)

    async def eject_all(
        self,
        keep_lock: bool = False,
        owner_token: str | None = None,
    ) -> list[dict[str, Any]]:
        """記録済みモデルをすべて eject する。"""
        # 実行中ジョブがあるときは所有者以外の手動 eject を拒否する。
        if self.gpu.active_role and not self.gpu.is_owner(owner_token):
            raise GpuError("実行中ジョブのモデルは手動 eject できません。")
        acquired_here = False
        # prepare 中の隙間でも並行 unload しないよう、ロックが空くまで待つ。
        if not keep_lock:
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
            # 手動回復でも VRAM が戻ったかを再確認する。
            if not failed and not self._recovery_vram_ok(events):
                failed = [{"ejected": False, "warning": "手動 eject 後も VRAM 解放を確認できません。"}]
                self._halt(failed[0]["warning"])
            # すべて成功したときだけ停止状態を解除する。
            if not failed:
                self._halted = False
                self._halt_reason = None
                self._halt_used_mb = None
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
            # 一度も使っていない factory は unload しない。未使用 LLM で止めない。
            if role not in self.last_provider_ids and role not in self._residents:
                continue
            # 既に eject 済みなら fresh Provider へ再 unload しない。
            if role in self._ejected_roles and role not in self._residents:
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
        before = self.gpu.snapshot()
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
        # 解放確認のため、unload 前の使用量を残す。
        result["used_mb_before"] = before.used_mb
        result["used_mb_loaded"] = self._loaded_used_mb.get(role)
        # どの役割を外したかを後から追えるようにする。
        result["role"] = role
        self.last_events.append(result)
        # 履歴は直近だけ残す。
        self.last_events = self.last_events[-20:]
        if not result.get("ejected"):
            # 失敗時は先に止め、常駐記録の更新失敗で halt を落とさない。
            self._halt(
                result.get("warning")
                or result.get("detail")
                or f"{role} の Eject に失敗しました。"
            )
            self._keep_failed_resident(role, provider)
            raise GpuError(self._halt_reason or "Eject に失敗しました。")
        # 未ロードなら VRAM は元から減らない。Scheduler は止めない。
        if _was_never_loaded(result):
            result["ejected"] = True
            result["vram_verified"] = False
            result["vram_check"] = "not_loaded"
            self._residents.pop(role, None)
            self._loaded_used_mb.pop(role, None)
            self._ejected_roles.add(role)
            return result
        claimed_ejected = bool(result.get("ejected"))
        # settle 前の実測は遅れで誤判定しやすいので、先に待つ。
        await self._settle()
        # 成功申告のあと、GPU 実測で解放を確認する。
        result = self._verify_vram(result)
        if not result.get("ejected"):
            # 反映が遅れた場合だけ、もう一度待って再確認する。
            await self._settle()
            # 1 回目で落とした成功申告を戻し、減少確認で復元できるようにする。
            if claimed_ejected:
                result["ejected"] = True
                result.pop("warning", None)
            result = self._verify_vram(result)
        if not result.get("ejected"):
            # 解放未確認でも halt を先に立てる。
            self._halt(
                result.get("warning")
                or result.get("detail")
                or f"{role} の VRAM 解放を確認できませんでした。"
            )
            self._keep_failed_resident(role, provider)
            raise GpuError(self._halt_reason or "Eject に失敗しました。")
        # 成功した役割だけ記録から外す。
        self._residents.pop(role, None)
        self._loaded_used_mb.pop(role, None)
        # 再 unload しないよう eject 済みとして覚える。
        self._ejected_roles.add(role)
        return result

    def _verify_vram(self, result: dict[str, Any]) -> dict[str, Any]:
        """unload 後の VRAM を確認し、未検証なら明示する。"""
        snapshot = self.gpu.snapshot()
        result["snapshot"] = snapshot.__dict__
        provider_id = str(result.get("provider_id") or "")
        # Mock とクラウドは実 VRAM を使わないので検証対象外。
        if provider_id in {"mock", "cloud"} or not snapshot.available:
            result["vram_verified"] = False
            result["vram_check"] = "unverified"
            return result
        before = result.get("used_mb_before")
        peak = result.get("used_mb_loaded")
        worker = result.get("unload_kind") == "worker"
        # 実測が取れ、ピークまたは直前より減っていれば解放済みとみなす。
        if snapshot.used_mb is not None and (
            (isinstance(peak, int) and snapshot.used_mb < peak)
            or (isinstance(before, int) and snapshot.used_mb < before)
        ):
            result["vram_verified"] = True
            result["vram_check"] = "decreased"
            return result
        # Worker は generate 終了時点でプロセスが落ちていることがある。
        if worker and snapshot.used_mb is not None and isinstance(before, int):
            if snapshot.used_mb <= before:
                # 減っていない成功を verified と偽らない。
                result["vram_verified"] = False
                result["vram_check"] = "worker_exited_unverified"
                return result
            result["ejected"] = False
            result["vram_verified"] = False
            result["vram_check"] = "unchanged"
            result["warning"] = "Worker 終了後も VRAM 使用量が増えています。"
            return result
        # provider_id が空でも、実 GPU では解放確認を省略しない。
        if snapshot.available and provider_id not in {"mock", "cloud"}:
            result["ejected"] = False
            result["vram_verified"] = False
            result["vram_check"] = "unchanged"
            result["warning"] = "Eject 後も VRAM 使用量が減っていません。"
            return result
        result["vram_verified"] = False
        result["vram_check"] = "unverified"
        return result

    def _keep_failed_resident(self, role: str, provider: Any) -> None:
        """Eject 失敗時の常駐記録を残す。別インスタンスでも halt は維持する。"""
        existing = self._residents.get(role)
        # 記録が無い、または同じ Provider なら通常どおり残す。
        if existing is None or existing is provider:
            self.remember(role, provider)
            return
        # 別インスタンスが既に記録されていても、失敗した側を忘れない。
        self._residents[role] = provider
        self._ejected_roles.discard(role)

    def _recovery_vram_ok(self, events: list[dict[str, Any]]) -> bool:
        """手動 eject 後に、halt 時点より使用量が下がったかを見る。"""
        snapshot = self.gpu.snapshot()
        # 実測できない環境では、unload 成功申告を回復条件にする。
        if not snapshot.available or snapshot.used_mb is None:
            return True
        if self._halt_used_mb is None:
            return True
        # 使用量が下がっていれば回復してよい。
        if snapshot.used_mb < self._halt_used_mb:
            return True
        # Mock / 未検証だけの成功は、実測できない場合と同じ扱いにする。
        if events and all(
            str(item.get("provider_id") or "") in {"mock", "cloud"}
            or item.get("not_loaded") is True
            or item.get("vram_check") in {
                "unverified",
                "not_loaded",
                "worker_exited_unverified",
            }
            for item in events
        ):
            return True
        # 使用量が戻っていない実 GPU では回復扱いにしない。
        return False

    def _halt(self, reason: str) -> None:
        """Eject 失敗後の新規ロードを止める。"""
        self._halted = True
        self._halt_reason = reason
        used = self.gpu.snapshot().used_mb
        # 回復時の比較用に、止めた時点の使用量を残す。
        if used is not None:
            self._halt_used_mb = used

    async def _settle(self) -> None:
        """VRAM 解放の反映待ち。テストでは 0 にできる。"""
        # 待機不要ならすぐ戻る。
        if self.settle_ms <= 0:
            return
        # ミリ秒指定を秒へ直して待つ。
        await asyncio.sleep(self.settle_ms / 1000)


def _was_never_loaded(result: dict[str, Any]) -> bool:
    """unload 結果が未ロードだったかを返す。"""
    # 明示フラグがあればそれを正とする。
    if result.get("not_loaded") is True:
        return True
    if result.get("unload_kind") == "not_loaded":
        return True
    return False
