"""モデル定義に従って取得、再利用、検証を行う。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from modelforge.config import AppConfig, remap_destination
from modelforge.download.http import download_http
from modelforge.download.huggingface import download_huggingface_file
from modelforge.download.progress import ProgressCallback, emit_progress
from modelforge.download.verify import is_complete, verify_file
from modelforge.errors import DownloadError
from modelforge.license_gate import DownloadConsent, ensure_download_allowed
from modelforge.registry import ModelEntry, ModelFile, files_for_variant


@dataclass(frozen=True)
class FileResult:
    """1 ファイル分の取得結果。"""

    path: Path
    skipped: bool


@dataclass(frozen=True)
class DownloadResult:
    """モデル 1 件分の取得結果。"""

    model_id: str
    files: tuple[FileResult, ...]


def download_model(
    model: ModelEntry,
    config: AppConfig,
    consent: DownloadConsent,
    *,
    variant_id: str | None = None,
    force: bool = False,
    on_progress: ProgressCallback | None = None,
) -> DownloadResult:
    """ライセンス確認後に必要ファイルを取得する。"""
    # 無効、ライセンス未確認、gated はここで止める。
    ensure_download_allowed(model, consent)
    files = files_for_variant(model, variant_id)
    results: list[FileResult] = []
    file_count = len(files)
    for index, spec in enumerate(files, start=1):
        # これから取るファイル番号を先に通知する。
        emit_progress(
            on_progress,
            filename=spec.filename,
            file_index=index,
            file_count=file_count,
            downloaded_bytes=0,
            total_bytes=spec.size_bytes,
            file_ratio=0.0,
            progress=((index - 1) / file_count) if file_count else 0.0,
        )
        results.append(
            _download_one_file(
                model,
                spec,
                config,
                force=force,
                file_index=index,
                file_count=file_count,
                on_progress=on_progress,
            )
        )
        # 1 ファイル終わるごとに全体進捗を進める。
        emit_progress(
            on_progress,
            filename=spec.filename,
            file_index=index,
            file_count=file_count,
            file_ratio=1.0,
            progress=(index / file_count) if file_count else 1.0,
        )
    return DownloadResult(model_id=model.id, files=tuple(results))


def _download_one_file(
    model: ModelEntry,
    spec: ModelFile,
    config: AppConfig,
    *,
    force: bool,
    file_index: int = 1,
    file_count: int = 1,
    on_progress: ProgressCallback | None = None,
) -> FileResult:
    """1 ファイルを既存判定してから取得し、最後に検証する。"""
    destination = remap_destination(spec.destination, config)
    # 検証済みの既存ファイルは再取得しない。
    if not force and is_complete(destination, spec):
        emit_progress(
            on_progress,
            filename=spec.filename,
            file_index=file_index,
            file_count=file_count,
            downloaded_bytes=spec.size_bytes,
            total_bytes=spec.size_bytes,
            file_ratio=1.0,
            skipped=True,
        )
        return FileResult(path=destination, skipped=True)

    def _file_progress(payload: dict[str, object]) -> None:
        # ファイル内比率をモデル全体の進捗へ写す。
        file_ratio = payload.get("file_ratio")
        overall = None
        ratio_value = 0.0
        # 比率が数値のときだけ全体進捗へ足す。
        if isinstance(file_ratio, (int, float)):
            ratio_value = float(file_ratio)
        if file_count:
            done = file_index - 1
            overall = (done + ratio_value) / file_count
        emit_progress(
            on_progress,
            filename=payload.get("filename") or spec.filename,
            file_index=file_index,
            file_count=file_count,
            downloaded_bytes=payload.get("downloaded_bytes"),
            total_bytes=payload.get("total_bytes") or spec.size_bytes,
            file_ratio=file_ratio,
            progress=overall,
        )

    method = model.download.method
    # 直接 URL 指定があれば HTTP を使う。
    if spec.url or method == "http":
        url = spec.url or _huggingface_resolve_url(model, spec)
        download_http(
            url,
            destination,
            timeout_seconds=config.download.timeout_seconds,
            retries=config.download.retries,
            partial_suffix=config.download.partial_suffix,
            on_progress=_file_progress,
        )
    elif method == "huggingface_hub":
        repository = str(model.source.get("repository") or "").strip()
        revision = str(model.source.get("revision") or "main").strip() or "main"
        # リポジトリ名が無い定義では Hub 取得できない。
        if not repository:
            raise DownloadError(f"モデル {model.id} に repository がありません。")
        download_huggingface_file(
            repository=repository,
            filename=spec.filename,
            revision=revision,
            destination=destination,
            cache_dir=config.storage.cache / "huggingface",
            resumable=model.download.resumable,
            on_progress=_file_progress,
            gated=model.download.gated,
            authentication_required=model.download.authentication_required,
        )
    else:
        raise DownloadError(f"未対応の download.method です: {method}")

    # 取得後にサイズとハッシュを確認し、壊れていれば利用可能にしない。
    verify_file(destination, spec)
    return FileResult(path=destination, skipped=False)


def _huggingface_resolve_url(model: ModelEntry, spec: ModelFile) -> str:
    """Hugging Face の resolve URL を組み立てる。"""
    repository = str(model.source.get("repository") or "").strip()
    revision = str(model.source.get("revision") or "main").strip() or "main"
    if not repository:
        raise DownloadError("直接 URL を組み立てる repository がありません。")
    return (
        f"https://huggingface.co/{repository}/resolve/{revision}/{spec.filename}"
    )
