"""リポジトリ位置と保存先パスの解決。"""

from __future__ import annotations

import os
from pathlib import Path


def find_repo_root(start: Path | None = None) -> Path:
    """設定ファイルを目印にリポジトリルートを探す。"""
    # 呼び出し側が起点を渡さなければカレントディレクトリから探す。
    current = (start or Path.cwd()).resolve()
    # 自分自身と親を順に見て、registry がある場所をルートとみなす。
    for candidate in [current, *current.parents]:
        registry = candidate / "configs" / "models" / "registry.yaml"
        # registry が見つかったディレクトリを返す。
        if registry.is_file():
            return candidate
    # 見つからない場合はカレントを返し、後段の読込でエラーにする。
    return current


def resolve_path(path_value: str | Path, root: Path) -> Path:
    """相対パスをリポジトリルート基準の絶対パスへ変換する。"""
    # 文字列でも Path でも同じ扱いにする。
    path = Path(path_value)
    # 既に絶対パスならそのまま正規化する。
    if path.is_absolute():
        return path.resolve()
    # 相対パスはルートと結合して正規化する。
    return (root / path).resolve()


def env_or_default(name: str, default: str) -> str:
    """環境変数があればそれを、なければ既定値を返す。"""
    # 空文字は未設定と同じ扱いにする。
    value = os.environ.get(name, "").strip()
    # 値があれば環境変数を優先する。
    if value:
        return value
    # 未設定なら設定ファイル側の既定値を使う。
    return default
