"""ダウンロード進捗の通知。端末表示とは別に UI へ渡す。"""

from __future__ import annotations

from typing import Any, Callable

# UI やジョブ状態へ進捗を渡すコールバック。
ProgressCallback = Callable[[dict[str, Any]], None]


def emit_progress(
    callback: ProgressCallback | None,
    **payload: Any,
) -> None:
    """コールバックがあるときだけ進捗を通知する。"""
    # 未指定なら CLI の tqdm だけを使う。
    if callback is None:
        return
    callback(dict(payload))


def ratio(downloaded: int | None, total: int | None) -> float | None:
    """総量が分かるときだけ 0〜1 の比率を返す。"""
    # 総量不明なら比率を作らない。
    if downloaded is None or total is None or total <= 0:
        return None
    # 再開や誤差で 1 を超えないようにする。
    return max(0.0, min(1.0, float(downloaded) / float(total)))
