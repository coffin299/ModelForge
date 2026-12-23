"""直接 URL 向けの HTTP ストリーミング取得。"""

from __future__ import annotations

import time
from pathlib import Path

import requests
from tqdm import tqdm

from modelforge.download.progress import ProgressCallback, emit_progress, ratio
from modelforge.errors import DownloadError

# 進捗表示と再開判定に使う読み込み単位。
_CHUNK_SIZE = 1024 * 256


def download_http(
    url: str,
    destination: Path,
    *,
    timeout_seconds: int,
    retries: int,
    partial_suffix: str,
    headers: dict[str, str] | None = None,
    on_progress: ProgressCallback | None = None,
) -> Path:
    """URL から destination へストリーミング保存する。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial_path = destination.with_name(destination.name + partial_suffix)
    last_error: Exception | None = None

    # 指定回数まで再開可能な取得を試す。
    for attempt in range(1, retries + 1):
        try:
            _download_once(
                url=url,
                destination=destination,
                partial_path=partial_path,
                timeout_seconds=timeout_seconds,
                headers=headers or {},
                on_progress=on_progress,
            )
            return destination
        except (OSError, requests.RequestException, DownloadError) as exc:
            last_error = exc
            # 最終試行でなければ少し待って再開する。
            if attempt < retries:
                time.sleep(min(2 ** attempt, 8))
    raise DownloadError(f"HTTP ダウンロードに失敗しました: {url}") from last_error


def _download_once(
    *,
    url: str,
    destination: Path,
    partial_path: Path,
    timeout_seconds: int,
    headers: dict[str, str],
    on_progress: ProgressCallback | None = None,
) -> None:
    """1 回分の取得。途中ファイルがあれば Range で再開する。"""
    request_headers = dict(headers)
    existing = partial_path.stat().st_size if partial_path.is_file() else 0
    # 途中ファイルがあるときだけ再開要求を付ける。
    if existing > 0:
        request_headers["Range"] = f"bytes={existing}-"

    with requests.get(
        url,
        stream=True,
        timeout=timeout_seconds,
        headers=request_headers,
    ) as response:
        # 認証失敗などは本文を待たずに失敗させる。
        if response.status_code in {401, 403}:
            raise DownloadError(f"認証または権限エラーです: HTTP {response.status_code}")
        # 再開要求が拒否されたら途中ファイルを捨ててやり直す。
        if existing > 0 and response.status_code == 200:
            partial_path.unlink(missing_ok=True)
            existing = 0
        elif existing > 0 and response.status_code != 206:
            raise DownloadError(
                f"再開ダウンロードに失敗しました: HTTP {response.status_code}"
            )
        elif existing == 0 and response.status_code != 200:
            raise DownloadError(f"ダウンロードに失敗しました: HTTP {response.status_code}")

        total = _content_total(response, existing)
        mode = "ab" if existing > 0 else "wb"
        downloaded = existing
        # 開始時点の再開位置も UI へ渡す。
        emit_progress(
            on_progress,
            filename=destination.name,
            downloaded_bytes=downloaded,
            total_bytes=total,
            file_ratio=ratio(downloaded, total),
        )
        with partial_path.open(mode) as handle:
            with tqdm(
                total=total,
                initial=existing,
                unit="B",
                unit_scale=True,
                desc=destination.name,
            ) as progress:
                for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
                    # 空チャンクは keep-alive の可能性があるので飛ばす。
                    if not chunk:
                        continue
                    handle.write(chunk)
                    progress.update(len(chunk))
                    downloaded += len(chunk)
                    # 画面側がポーリングできるよう、チャンクごとに進捗を渡す。
                    emit_progress(
                        on_progress,
                        filename=destination.name,
                        downloaded_bytes=downloaded,
                        total_bytes=total,
                        file_ratio=ratio(downloaded, total),
                    )

    # 完了した一時ファイルを本番名へ置き換える。
    partial_path.replace(destination)


def _content_total(response: requests.Response, existing: int) -> int | None:
    """進捗バー用の総バイト数を推定する。"""
    content_range = response.headers.get("Content-Range")
    # Content-Range があれば全体サイズを使う。
    if content_range and "/" in content_range:
        total_text = content_range.rsplit("/", 1)[-1]
        if total_text.isdigit():
            return int(total_text)
    content_length = response.headers.get("Content-Length")
    # 通常応答は Content-Length、再開時は既存分を足す。
    if content_length and content_length.isdigit():
        length = int(content_length)
        return existing + length if response.status_code == 206 else length
    return None
