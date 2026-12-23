"""Hugging Face Hub からのファイル取得。"""

from __future__ import annotations

import shutil
from pathlib import Path

from tqdm import tqdm

from modelforge.auth import get_hf_token
from modelforge.download.progress import ProgressCallback, emit_progress, ratio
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
    on_progress: ProgressCallback | None = None,
    gated: bool = False,
    authentication_required: bool = False,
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
    tqdm_class = _progress_tqdm(destination.name, on_progress)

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
            tqdm_class=tqdm_class,
        )
    except Exception as exc:  # noqa: BLE001 - 取得失敗を共通例外へ包む
        raise DownloadError(
            format_hf_download_error(
                repository,
                filename,
                exc,
                gated=gated,
                authentication_required=authentication_required,
            )
        ) from exc

    downloaded_path = Path(downloaded)
    # Hub 側の配置と registry の保存先が違う場合だけ移す。
    if downloaded_path.resolve() != destination.resolve():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(downloaded_path, destination)
    size = destination.stat().st_size if destination.is_file() else None
    # 完了時点のサイズを 100% として通知する。
    emit_progress(
        on_progress,
        filename=destination.name,
        downloaded_bytes=size,
        total_bytes=size,
        file_ratio=1.0 if size else None,
    )
    return destination


def format_hf_download_error(
    repository: str,
    filename: str,
    exc: Exception,
    *,
    gated: bool = False,
    authentication_required: bool = False,
) -> str:
    """Hub 取得失敗を、次に取る操作が分かる文へ整える。"""
    detail = _safe_error_detail(exc)
    lowered = detail.lower()
    needs_auth = gated or authentication_required
    token_set = bool(get_hf_token())
    page = f"https://huggingface.co/{repository}"
    # 権限不足や gated は、トークン有無とアクセス権不足を分けて案内する。
    if needs_auth or _looks_like_auth_error(lowered):
        # トークンはあるのに gated 側で拒否された場合は、再設定ではなく同意を促す。
        if token_set and _looks_like_missing_access(lowered):
            return (
                f"Hugging Face からの取得に失敗しました: {repository}/{filename}。"
                f" HF_TOKEN は設定済みですが、このアカウントには {repository} へのアクセス権がありません。"
                f" {page} をトークンと同じ Hugging Face アカウントで開き、利用条件へ同意してください。"
                " 同意後に再度取得してください。"
                f" 詳細: {detail}"
            )
        # トークンがあるのに 401 なら、値の無効や権限不足を先に疑う。
        if token_set and _looks_like_invalid_token(lowered):
            return (
                f"Hugging Face からの取得に失敗しました: {repository}/{filename}。"
                " HF_TOKEN は設定済みですが、Hugging Face が認証を拒否しました。"
                " トークンが有効か、gated モデルを読める権限があるかを確認してください。"
                f" 詳細: {detail}"
            )
        return (
            f"Hugging Face からの取得に失敗しました: {repository}/{filename}。"
            f" {page} で利用条件に同意し、"
            " HF_TOKEN または HUGGINGFACE_HUB_TOKEN を設定してください。"
            f" 詳細: {detail}"
        )
    return (
        f"Hugging Face からの取得に失敗しました: {repository}/{filename}。"
        f" 詳細: {detail}"
    )


def _looks_like_auth_error(lowered: str) -> bool:
    """認証不足らしい文言かを判定する。"""
    markers = (
        "gated",
        "401",
        "403",
        "unauthorized",
        "forbidden",
        "authentication",
        "access to model",
        "restricted",
    )
    return any(marker in lowered for marker in markers)


def _looks_like_missing_access(lowered: str) -> bool:
    """トークンはあるが、リポジトリへのアクセス権が無い文言かを判定する。"""
    markers = (
        "authorized list",
        "ask for access",
        "cannot access gated",
        "gated repo",
        "403",
        "forbidden",
        "access to model",
        "restricted",
    )
    return any(marker in lowered for marker in markers)


def _looks_like_invalid_token(lowered: str) -> bool:
    """トークン自体が拒否された文言かを判定する。"""
    markers = (
        "401",
        "unauthorized",
        "invalid token",
        "invalid user token",
    )
    return any(marker in lowered for marker in markers)


def _safe_error_detail(exc: Exception) -> str:
    """例外文からトークン値を除いて返す。"""
    detail = str(exc).strip() or exc.__class__.__name__
    token = get_hf_token()
    # 環境変数の値が例外へ混ざっていれば伏せる。
    if token:
        detail = detail.replace(token, "<redacted>")
    return detail


def _progress_tqdm(filename: str, on_progress: ProgressCallback | None) -> type[tqdm]:
    """Hub 取得の tqdm 更新を UI コールバックへ転送する。"""

    class _HubProgress(tqdm):
        def update(self, n: float | None = 1) -> bool | None:
            # 端末向けの進捗はそのまま残す。
            result = super().update(n)
            emit_progress(
                on_progress,
                filename=filename,
                downloaded_bytes=int(self.n or 0),
                total_bytes=int(self.total) if self.total else None,
                file_ratio=ratio(int(self.n or 0), int(self.total) if self.total else None),
            )
            return result

    return _HubProgress
