"""ライセンスと有効状態に基づく取得可否の判定。"""

from __future__ import annotations

from dataclasses import dataclass

from modelforge.errors import LicenseGateError
from modelforge.registry import ModelEntry

# 追加条件なしで商用利用できると判断できる識別子だけを許可扱いにする。
_PERMISSIVE_COMMERCIAL = {"true", "yes", "allowed"}


@dataclass(frozen=True)
class DownloadConsent:
    """利用者が明示した取得許可。"""

    accept_license: bool = False
    allow_disabled: bool = False


def license_requires_explicit_accept(model: ModelEntry) -> bool:
    """自動許可してはならないライセンス状態かを返す。"""
    license_info = model.license
    identifier = license_info.identifier.lower()
    # 識別子不明は利用可能と判断しない。
    if identifier in {"", "unknown"}:
        return True
    # 商用利用が不明または条件付きなら明示同意を求める。
    if license_info.commercial_use.lower() not in _PERMISSIVE_COMMERCIAL:
        return True
    # 再配布条件が不明なら明示同意を求める。
    if license_info.redistribution.lower() in {"", "unknown"}:
        return True
    # Territory 制限があるモデルは地域条件の確認を必須にする。
    if license_info.territory_excludes:
        return True
    return False


def ensure_download_allowed(model: ModelEntry, consent: DownloadConsent) -> None:
    """取得してよいかを検査し、不足があれば拒否する。"""
    # 無効モデルは自動取得も通常取得も止める。
    if not model.enabled and not consent.allow_disabled:
        raise LicenseGateError(
            f"モデル {model.id} は無効です。"
            " 取得するには --allow-disabled が必要です。"
        )
    # ライセンス上の確認が必要な場合は同意フラグを必須にする。
    if license_requires_explicit_accept(model) and not consent.accept_license:
        raise LicenseGateError(
            f"モデル {model.id} はライセンス確認が必要です。"
            " 取得するには --accept-license が必要です。"
        )
    # gated モデルは利用規約同意と権限確認を先に済ませる必要がある。
    if model.download.gated and not consent.accept_license:
        raise LicenseGateError(
            f"モデル {model.id} は gated です。"
            " 利用規約への同意後に --accept-license を付けてください。"
        )
