"""モデル定義に従って取得、再利用、検証を行う。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from modelforge.config import AppConfig, remap_destination
from modelforge.download.http import download_http
from modelforge.download.huggingface import download_huggingface_file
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
) -> DownloadResult:
    """ライセンス確認後に必要ファイルを取得する。"""
    # 無効、ライセンス未確認、gated はここで止める。
    ensure_download_allowed(model, consent)
    files = files_for_variant(model, variant_id)
    results: list[FileResult] = []
    for spec in files:
        results.append(
            _download_one_file(model, spec, config, force=force)
        )
    return DownloadResult(model_id=model.id, files=tuple(results))


def _download_one_file(
    model: ModelEntry,
    spec: ModelFile,
    config: AppConfig,
    *,
    force: bool,
) -> FileResult:
    """1 ファイルを既存判定してから取得し、最後に検証する。"""
    destination = remap_destination(spec.destination, config)
    # 検証済みの既存ファイルは再取得しない。
    if not force and is_complete(destination, spec):
        return FileResult(path=destination, skipped=True)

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
