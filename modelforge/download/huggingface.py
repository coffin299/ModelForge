"""Hugging Face Hub からのファイル取得。"""

from __future__ import annotations

import shutil
from pathlib import Path

from modelforge.auth import get_hf_token
from modelforge.errors import DownloadError


def local_dir_for(destination: Path, filename: str) -> Path:
    """filename の階層を除いた local_dir を求める。"""
    local_dir = destination
    # Hub の相対ファイル名と同じ階層だけ親へ戻す。
    for _ in Path(filename).parts:
        local_dir = local_dir.parent
    return local_dir


def download_huggingface_file(
    *,
    repository: str,
    filename: str,
    revision: str,
    destination: Path,
    cache_dir: Path,
    resumable: bool,
) -> Path:
    """公式ライブラリで 1 ファイルを取得し、指定保存先へ置く。"""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise DownloadError(
            "huggingface_hub が入っていません。requirements.txt を導入してください。"
        ) from exc

    destination.parent.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    token = get_hf_token()
    local_dir = local_dir_for(destination, filename)

    try:
        # local_dir 配下へ Hub と同じ相対パスで配置する。
        downloaded = hf_hub_download(
            repo_id=repository,
            filename=filename,
            revision=revision,
            cache_dir=str(cache_dir),
            local_dir=str(local_dir),
            token=token,
            force_download=not resumable,
        )
    except Exception as exc:  # noqa: BLE001 - 取得失敗を共通例外へ包む
        raise DownloadError(
            f"Hugging Face からの取得に失敗しました: {repository}/{filename}"
        ) from exc

    downloaded_path = Path(downloaded)
    # Hub 側の配置と registry の保存先が違う場合だけ移す。
    if downloaded_path.resolve() != destination.resolve():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(downloaded_path, destination)
    return destination
