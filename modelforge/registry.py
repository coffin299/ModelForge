"""モデルレジストリの読込と検索。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from modelforge.errors import RegistryError


@dataclass(frozen=True)
class ModelFile:
    """取得対象ファイル 1 件分の定義。"""

    filename: str
    destination: str
    size_bytes: int | None
    sha256: str | None
    required: bool = True
    url: str | None = None


@dataclass(frozen=True)
class ModelVariant:
    """同一リポジトリ内の派生モデル定義。"""

    id: str
    description: str
    default: bool
    files: tuple[ModelFile, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class LicenseInfo:
    """モデルのライセンス情報。"""

    identifier: str
    url: str | None
    commercial_use: str
    redistribution: str
    territory_excludes: tuple[str, ...]
    notes: tuple[str, ...]
    name: str | None = None


@dataclass(frozen=True)
class DownloadInfo:
    """取得方法と認証要否。"""

    method: str
    authentication_required: bool
    gated: bool
    resumable: bool
    auto_download: bool


@dataclass(frozen=True)
class ModelEntry:
    """レジストリ上のモデル 1 件。"""

    id: str
    name: str
    category: str
    description: str
    enabled: bool
    status: str
    source: dict[str, Any]
    files: tuple[ModelFile, ...]
    variants: tuple[ModelVariant, ...]
    download: DownloadInfo
    license: LicenseInfo
    requirements: dict[str, Any]


def _as_optional_int(value: Any) -> int | None:
    """未設定は None、それ以外は整数へ変換する。"""
    # YAML の null はそのまま未確認として扱う。
    if value is None:
        return None
    return int(value)


def _as_optional_str(value: Any) -> str | None:
    """未設定や空文字は None にする。"""
    # ハッシュ未確認を空文字と区別する。
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _parse_file(raw: dict[str, Any]) -> ModelFile:
    """ファイル定義を検証して ModelFile にする。"""
    filename = str(raw.get("filename") or "").strip()
    destination = str(raw.get("destination") or "").strip()
    # ファイル名と保存先は必須。
    if not filename or not destination:
        raise RegistryError("files には filename と destination が必要です。")
    return ModelFile(
        filename=filename,
        destination=destination,
        size_bytes=_as_optional_int(raw.get("size_bytes")),
        sha256=_as_optional_str(raw.get("sha256")),
        required=bool(raw.get("required", True)),
        url=_as_optional_str(raw.get("url")),
    )


def _parse_license(raw: dict[str, Any] | None) -> LicenseInfo:
    """ライセンス欄を読み、欠けていれば unknown 扱いにする。"""
    data = raw or {}
    identifier = str(data.get("identifier") or "unknown").strip() or "unknown"
    commercial = str(data.get("commercial_use") or "unknown").strip() or "unknown"
    redistribution = str(data.get("redistribution") or "unknown").strip()
    redistribution = redistribution or "unknown"
    excludes = tuple(str(item) for item in (data.get("territory_excludes") or []))
    notes = tuple(str(item) for item in (data.get("notes") or []))
    return LicenseInfo(
        identifier=identifier,
        url=_as_optional_str(data.get("url")),
        commercial_use=commercial,
        redistribution=redistribution,
        territory_excludes=excludes,
        notes=notes,
        name=_as_optional_str(data.get("name")),
    )


def _parse_download(raw: dict[str, Any] | None) -> DownloadInfo:
    """ダウンロード方法の既定値を補って返す。"""
    data = raw or {}
    return DownloadInfo(
        method=str(data.get("method") or "huggingface_hub"),
        authentication_required=bool(data.get("authentication_required", False)),
        gated=bool(data.get("gated", False)),
        resumable=bool(data.get("resumable", True)),
        auto_download=bool(data.get("auto_download", False)),
    )


def _parse_variant(raw: dict[str, Any]) -> ModelVariant:
    """バリアント定義を読み込む。"""
    variant_id = str(raw.get("id") or "").strip()
    # バリアント ID が無い定義は不正とする。
    if not variant_id:
        raise RegistryError("variants には id が必要です。")
    files = tuple(_parse_file(item) for item in (raw.get("files") or []))
    return ModelVariant(
        id=variant_id,
        description=str(raw.get("description") or ""),
        default=bool(raw.get("default", False)),
        files=files,
    )


def _parse_model(raw: dict[str, Any]) -> ModelEntry:
    """モデル 1 件を検証して ModelEntry にする。"""
    model_id = str(raw.get("id") or "").strip()
    # 一意 ID が無いエントリは登録できない。
    if not model_id:
        raise RegistryError("models の各要素には id が必要です。")
    files_raw = raw.get("files") or []
    # 取得対象ファイルが空の定義は使えない。
    if not files_raw:
        raise RegistryError(f"モデル {model_id} に files がありません。")
    source = raw.get("source") or {}
    # 提供元情報は辞書以外を拒否する。
    if not isinstance(source, dict):
        raise RegistryError(f"モデル {model_id} の source が不正です。")
    return ModelEntry(
        id=model_id,
        name=str(raw.get("name") or model_id),
        category=str(raw.get("category") or "unknown"),
        description=str(raw.get("description") or "").strip(),
        enabled=bool(raw.get("enabled", False)),
        status=str(raw.get("status") or "unknown"),
        source=source,
        files=tuple(_parse_file(item) for item in files_raw),
        variants=tuple(_parse_variant(item) for item in (raw.get("variants") or [])),
        download=_parse_download(raw.get("download")),
        license=_parse_license(raw.get("license")),
        requirements=dict(raw.get("requirements") or {}),
    )


def load_registry(path: Path) -> list[ModelEntry]:
    """registry.yaml を読み、モデル一覧を返す。"""
    # ファイルが無ければ導入手順を案内できるよう失敗させる。
    if not path.is_file():
        raise RegistryError(f"レジストリが見つかりません: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    # ルートは mapping である必要がある。
    if not isinstance(data, dict):
        raise RegistryError("レジストリの形式が不正です。")
    models_raw = data.get("models")
    # models が無い、または配列でない場合は不正。
    if not isinstance(models_raw, list):
        raise RegistryError("レジストリの models は配列である必要があります。")

    models = [_parse_model(item) for item in models_raw]
    ids = [model.id for model in models]
    # ID 重複は後段の検索を壊すので拒否する。
    if len(ids) != len(set(ids)):
        raise RegistryError("レジストリに重複したモデル ID があります。")
    return models


def get_model(models: list[ModelEntry], model_id: str) -> ModelEntry:
    """ID でモデルを探す。見つからなければエラーにする。"""
    for model in models:
        # 完全一致したエントリを返す。
        if model.id == model_id:
            return model
    raise RegistryError(f"モデルが見つかりません: {model_id}")


def files_for_variant(
    model: ModelEntry,
    variant_id: str | None = None,
) -> tuple[ModelFile, ...]:
    """既定または指定バリアントの取得ファイル一覧を返す。"""
    # 指定が無ければモデル本体の files を使う。
    if not variant_id:
        return model.files
    for variant in model.variants:
        # 一致したバリアントに files があればそれを使う。
        if variant.id == variant_id:
            return variant.files or model.files
    raise RegistryError(f"バリアントが見つかりません: {variant_id}")
