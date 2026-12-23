"""保存先の作成と安全なパス検証。"""

from __future__ import annotations

import hashlib
from pathlib import Path

from modelforge.config import AppConfig
from modelforge.errors import StorageError

# 読み込みを許可する画像拡張子。
ALLOWED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
# スキャン対象のモデル拡張子。
MODEL_SUFFIXES = {".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf"}
# アップロード上限。巨大ファイルの無制限読込を防ぐ。
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
# 3D 成果物の読込上限。無制限読込を防ぐ。
MAX_MESH_BYTES = 512 * 1024 * 1024
# 再取り込みを許可する 3D 拡張子。
ALLOWED_MESH_SUFFIXES = {".glb", ".gltf", ".fbx", ".obj", ".blend"}


def ensure_storage_dirs(config: AppConfig) -> None:
    """設定された保存先ディレクトリを用意する。既存ファイルは動かさない。"""
    for path in (
        config.storage.models,
        config.storage.outputs,
        config.storage.cache,
        config.storage.runtime,
        config.storage.data,
        config.storage.loras,
        config.storage.llm,
        config.storage.characters,
        config.storage.generated,
        config.storage.datasets,
    ):
        # ディレクトリだけ作り、中身の移動や削除はしない。
        path.mkdir(parents=True, exist_ok=True)


_DENIED_NAMES = {
    ".env",
    ".envrc",
    ".git",
    ".hg",
    ".svn",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    "credentials.json",
}
_DENIED_SUFFIXES = {".pem", ".key", ".p12", ".pfx"}


def safe_storage_id(value: str | None, label: str = "id") -> str | None:
    """保存パスに使う識別子を英数字と限定記号だけにする。"""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    # 区切り文字や親ディレクトリ参照は拒否する。
    if any(token in text for token in ("/", "\\", "..")):
        raise StorageError(f"不正な {label} です: {value}")
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
    if any(char not in allowed for char in text):
        raise StorageError(f"不正な {label} です: {value}")
    return text


def allowed_roots(config: AppConfig) -> tuple[Path, ...]:
    """読み書きを許可するルート一覧を返す。リポジトリ全体は含めない。"""
    return (
        config.storage.models.resolve(),
        config.storage.outputs.resolve(),
        config.storage.cache.resolve(),
        config.storage.runtime.resolve(),
        config.storage.data.resolve(),
        config.storage.loras.resolve(),
        config.storage.llm.resolve(),
        config.storage.characters.resolve(),
        config.storage.generated.resolve(),
        config.storage.datasets.resolve(),
    )


def scan_roots(config: AppConfig) -> tuple[Path, ...]:
    """モデルスキャンを許可するルート。"""
    return (
        config.storage.models.resolve(),
        config.storage.loras.resolve(),
        config.storage.llm.resolve(),
    )


def resolve_user_path(path_value: str | Path, config: AppConfig) -> Path:
    """ユーザー指定パスを許可ルート内に限定して解決する。"""
    path = Path(path_value)
    resolved = path.resolve() if path.is_absolute() else (config.root / path).resolve()
    # 秘密ファイルや VCS 内部は許可ルート内でも拒否する。
    if _is_denied_path(resolved):
        raise StorageError(f"許可されていないパスです: {resolved}")
    for root in allowed_roots(config):
        # 許可ルート配下なら受け入れる。
        if resolved == root or root in resolved.parents:
            return resolved
    raise StorageError(f"許可されていないパスです: {resolved}")


def _is_denied_path(path: Path) -> bool:
    """秘密ファイル名と鍵拡張子を拒否する。"""
    name = path.name.lower()
    # .env.local のような派生名も拒否する。
    if name in {item.lower() for item in _DENIED_NAMES} or name.startswith(".env"):
        return True
    if path.suffix.lower() in _DENIED_SUFFIXES:
        return True
    return any(part.lower() in {item.lower() for item in _DENIED_NAMES} for part in path.parts)


def resolve_scan_path(path_value: str | Path, config: AppConfig) -> Path:
    """スキャン対象をモデル保存先配下へ限定する。"""
    path = Path(path_value)
    resolved = path.resolve() if path.is_absolute() else (config.root / path).resolve()
    for root in scan_roots(config):
        if resolved == root or root in resolved.parents:
            return resolved
    raise StorageError(f"スキャンが許可されていないパスです: {resolved}")


def sha256_file(path: Path) -> str:
    """ファイルの SHA256 を返す。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def validate_image_file(path: Path) -> None:
    """画像の拡張子とサイズを検証する。"""
    if path.suffix.lower() not in ALLOWED_IMAGE_SUFFIXES:
        raise StorageError(f"未対応の画像形式です: {path.suffix}")
    if not path.is_file():
        raise StorageError(f"画像が見つかりません: {path}")
    if path.stat().st_size > MAX_UPLOAD_BYTES:
        raise StorageError("画像サイズが上限を超えています。")


def validate_mesh_file(path: Path) -> None:
    """3D ファイルの拡張子とサイズを検証する。"""
    if path.suffix.lower() not in ALLOWED_MESH_SUFFIXES:
        raise StorageError(f"未対応の 3D 形式です: {path.suffix}")
    if not path.is_file():
        raise StorageError(f"3D ファイルが見つかりません: {path}")
    if path.stat().st_size > MAX_MESH_BYTES:
        raise StorageError("3D ファイルサイズが上限を超えています。")
