"""ローカルエンジンの取得元、整合性、実行ファイルを確認する。"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit
from urllib.request import getproxies

from modelforge.config import AppConfig
from modelforge.env_settings import is_allowed_executable
from modelforge.errors import ConfigError, DownloadError
from modelforge.urlmask import mask_url_credentials

# llama.cpp の配布で実際に使われるホストだけを許可する。IP 直指定は通らない。
ALLOWED_DOWNLOAD_HOSTS = frozenset(
    {
        "api.github.com",
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "github-releases.githubusercontent.com",
    }
)
# 配布元リポジトリの資産 URL の先頭。
LLAMA_ASSET_PREFIX = "https://github.com/ggml-org/llama.cpp/releases/download/"
# Hunyuan3D の形状生成コードは、このコミットの内容だけを取得する。
HUNYUAN_COMMIT = "f8db63096c8282cb27354314d896feba5ba6ff8a"
HUNYUAN_SOURCE_PREFIX = (
    "https://raw.githubusercontent.com/Tencent-Hunyuan/Hunyuan3D-2/"
    f"{HUNYUAN_COMMIT}/"
)
# 1 資産の上限。現行の CUDA ランタイム（約 600MB）に余裕を持たせる。
MAX_ASSET_BYTES = 2 * 1024**3
# TLS の検証先を差し替えられる環境変数。取得経路の表示に使う。
_CA_ENV_NAMES = (
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
)
# llama.cpp の nightly タグは b と数字だけ。
_TAG_PATTERN = re.compile(r"b\d{1,8}")
_DIGEST_PATTERN = re.compile(r"sha256:([0-9a-fA-F]{64})")


def validate_download_url(url: str) -> str:
    """https の許可ホストだけを通す。"""
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise DownloadError("ダウンロード URL が不正です。") from exc
    safe = mask_url_credentials(url)
    # 平文や別スキームは中間者に差し替えられる。
    if parsed.scheme != "https":
        raise DownloadError(f"https 以外の取得元は使いません: {safe}")
    # userinfo はホスト偽装に使われる。
    if parsed.username is not None or parsed.password is not None:
        raise DownloadError(f"資格情報付きの取得元は使いません: {safe}")
    if (parsed.hostname or "").lower() not in ALLOWED_DOWNLOAD_HOSTS:
        raise DownloadError(f"許可していない取得元です: {safe}")
    if port not in (None, 443):
        raise DownloadError(f"許可していないポートです: {safe}")
    return url


def validate_source_url(url: str) -> str:
    """固定したコミットの Hunyuan3D ソースだけを通す。"""
    # 別リポジトリや別コミット、リダイレクト先の別ホストは使わない。
    if not url.startswith(HUNYUAN_SOURCE_PREFIX) or ".." in url:
        raise DownloadError(f"許可していない取得元です: {mask_url_credentials(url)}")
    return url


def validate_release_tag(tag: str) -> str:
    """URL やファイル名へ埋め込む前にタグ形式を確認する。"""
    if not _TAG_PATTERN.fullmatch(str(tag)):
        raise DownloadError(f"llama.cpp のタグ形式が不正です: {str(tag)[:40]!r}")
    return str(tag)


def parse_sha256_digest(digest: object) -> str:
    """GitHub の digest（sha256:...）を取り出す。無ければ導入しない。"""
    match = _DIGEST_PATTERN.fullmatch(str(digest or ""))
    if match is None:
        raise DownloadError("配布資産の SHA-256 digest が無いため導入しません。")
    return match.group(1).lower()


def network_route() -> dict[str, dict[str, str]]:
    """取得と pip が実際に使うプロキシと CA 指定を、資格情報を伏せて返す。"""
    # requests と pip は urllib と同じ方法（環境変数や Windows の設定）で決める。
    proxies = {
        scheme: _mask_proxy(value) for scheme, value in getproxies().items()
    }
    # 指定されている CA の環境変数だけを返す。
    ca_env = {
        name: os.environ[name] for name in _CA_ENV_NAMES if os.environ.get(name)
    }
    return {"proxies": proxies, "ca_env": ca_env}


def _mask_proxy(value: str) -> str:
    """スキーム無しの user:pass@host も伏せる。"""
    # URL 形式はそのまま共通の伏せ字処理に渡す。
    if "://" in value or "@" not in value:
        return mask_url_credentials(value)
    # 一時的にスキームを付けて解析し、付けた分は取り除く。
    return mask_url_credentials(f"http://{value}").removeprefix("http://")


def verify_file_digest(
    path: Path,
    sha256: str,
    size: int,
    check_abort: Callable[[], None] | None = None,
) -> None:
    """サイズと SHA-256 が一致しなければ、取得物を消して失敗にする。"""
    actual_size = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            # 大きい資産の照合中もキャンセルと期限を効かせる。
            if check_abort is not None:
                check_abort()
            digest.update(chunk)
    if actual_size == size and digest.hexdigest() == sha256:
        return
    # 改ざんや破損した取得物は残さない。展開もしない。
    path.unlink(missing_ok=True)
    raise DownloadError(f"ダウンロードの検証に失敗しました: {path.name}")


def assert_isolated_python(config: AppConfig, python: Path) -> None:
    """本体 Python や本体の venv へ torch を入れない・実行させない。"""
    candidate = Path(os.path.abspath(python))
    current = Path(os.path.abspath(sys.executable))
    # 起動中の本体インタプリタは拒否する。
    if candidate == current:
        raise ConfigError("本体 Python へ torch は入れません。")
    protected = [Path(os.path.abspath(config.root / ".venv"))]
    # 本体が venv 実行なら、その venv も守る。
    if sys.prefix != sys.base_prefix:
        protected.append(Path(os.path.abspath(sys.prefix)))
    for venv in protected:
        # venv の python は symlink なので、解決前後の両方で確認する。
        if venv in candidate.parents or venv.resolve() in candidate.resolve().parents:
            raise ConfigError("本体 .venv へ torch は入れません。")
    # venv でないのに本体と同じ実体を指すものは本体 Python とみなす。
    is_venv = (candidate.parent.parent / "pyvenv.cfg").is_file()
    if not is_venv and candidate.resolve() == current.resolve():
        raise ConfigError("本体 Python へ torch は入れません。")


def is_llama_server_executable(path: Path) -> bool:
    """llama-server という名前の実在ファイルだけを許可する。"""
    return is_allowed_executable("MODELFORGE_LLAMA_SERVER", path)


def is_worker_python(config: AppConfig, path: Path) -> bool:
    """Diffusers Worker に使ってよい独立 Python かを返す。"""
    if not is_allowed_executable("MODELFORGE_DIFFUSERS_PYTHON", path):
        return False
    try:
        assert_isolated_python(config, path)
    except ConfigError:
        return False
    return True
