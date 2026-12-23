"""ModelForge のコマンドライン入口。"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from modelforge.config import load_config
from modelforge.download.manager import download_model
from modelforge.errors import ModelForgeError
from modelforge.license_gate import DownloadConsent
from modelforge.registry import get_model, load_registry


def build_parser() -> argparse.ArgumentParser:
    """サブコマンド付きの引数パーサを作る。"""
    parser = argparse.ArgumentParser(
        prog="modelforge",
        description="ModelForge のモデル管理と画像生成",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list", help="登録モデルの一覧を表示する")

    info_parser = subparsers.add_parser("info", help="モデル定義を表示する")
    info_parser.add_argument("model_id", help="レジストリ上のモデル ID")

    download_parser = subparsers.add_parser("download", help="モデルを取得する")
    download_parser.add_argument("model_id", help="レジストリ上のモデル ID")
    download_parser.add_argument(
        "--variant",
        default=None,
        help="取得するバリアント ID",
    )
    download_parser.add_argument(
        "--accept-license",
        action="store_true",
        help="ライセンス条件を確認済みとして取得を許可する",
    )
    download_parser.add_argument(
        "--allow-disabled",
        action="store_true",
        help="enabled: false のモデル取得を許可する",
    )
    download_parser.add_argument(
        "--force",
        action="store_true",
        help="検証済みファイルがあっても再取得する",
    )
    serve_parser = subparsers.add_parser("serve", help="画像生成 UI と API を起動する")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8765)
    serve_parser.add_argument(
        "--no-browser",
        action="store_true",
        help="起動後に既定のブラウザを開かない",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI を実行し、終了コードを返す。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config()
        models = load_registry(config.registry_path)
        if args.command == "list":
            _print_list(models)
            return 0
        if args.command == "info":
            _print_info(get_model(models, args.model_id))
            return 0
        if args.command == "serve":
            import os

            # uvicorn は UI 起動時だけ読み込む。
            from modelforge.server import run_server

            host = str(args.host)
            token = os.environ.get("MODELFORGE_API_TOKEN", "").strip()
            loopback = host in {"127.0.0.1", "localhost", "::1"}
            # 外部公開時は無認証起動を拒否する。
            if not loopback and not token:
                raise ModelForgeError(
                    "0.0.0.0 など外部 bind では MODELFORGE_API_TOKEN が必要です。"
                )
            # UI 起動は Python 3.11 に固定する。
            if sys.version_info[:2] != (3, 11):
                current = ".".join(str(part) for part in sys.version_info[:3])
                raise ModelForgeError(
                    f"Python 3.11 が必要です。検出したバージョン: {current}"
                )
            if not loopback:
                print("警告: 外部インターフェースで待ち受けます。API トークン認証を使います。")
            # Host 許可リストが bind 先を見られるよう、起動前に残す。
            os.environ["MODELFORGE_BIND_HOST"] = host
            return run_server(host, args.port, open_browser=not args.no_browser)
        if args.command == "download":
            result = download_model(
                get_model(models, args.model_id),
                config,
                DownloadConsent(
                    accept_license=args.accept_license,
                    allow_disabled=args.allow_disabled,
                ),
                variant_id=args.variant,
                force=args.force,
            )
            for item in result.files:
                state = "skip" if item.skipped else "downloaded"
                print(f"{state}: {item.path}")
            return 0
        parser.error(f"未知のコマンドです: {args.command}")
        return 2
    except ModelForgeError as exc:
        # 想定内エラーはメッセージだけ出して失敗終了する。
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _print_list(models: list) -> None:
    """一覧を人が読める表形式で出す。"""
    if not models:
        print("登録モデルはありません。")
        return
    for model in models:
        enabled = "enabled" if model.enabled else "disabled"
        print(f"{model.id}\t{model.name}\t{enabled}\t{model.license.identifier}")


def _print_info(model) -> None:
    """モデル定義を JSON で出す。秘密情報は含めない。"""
    payload = {
        "id": model.id,
        "name": model.name,
        "category": model.category,
        "description": model.description,
        "enabled": model.enabled,
        "status": model.status,
        "source": model.source,
        "files": [
            {
                "filename": item.filename,
                "destination": item.destination,
                "size_bytes": item.size_bytes,
                "sha256": item.sha256,
            }
            for item in model.files
        ],
        "license": {
            "identifier": model.license.identifier,
            "url": model.license.url,
            "commercial_use": model.license.commercial_use,
            "redistribution": model.license.redistribution,
            "territory_excludes": list(model.license.territory_excludes),
            "notes": list(model.license.notes),
        },
        "requirements": model.requirements,
        "download": {
            "method": model.download.method,
            "authentication_required": model.download.authentication_required,
            "gated": model.download.gated,
            "auto_download": model.download.auto_download,
        },
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
