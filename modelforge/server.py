"""UI サーバの起動と、起動後に既定ブラウザを開く処理。"""

from __future__ import annotations

import threading
import webbrowser

import uvicorn

# 起動に失敗したときの終了コード。uvicorn.run と同じ値にする。
_STARTUP_FAILURE = 3
# 全インターフェース待ち受けは、ブラウザからはループバックで開く。
_WILDCARD_HOSTS = {"0.0.0.0": "127.0.0.1", "::": "::1"}


def browser_url(host: str, port: int) -> str:
    """待ち受け設定から、ブラウザで開く URL を作る。"""
    target = _WILDCARD_HOSTS.get(host, host)
    # IPv6 アドレスは URL 内で角括弧が必要。
    if ":" in target:
        target = f"[{target}]"
    return f"http://{target}:{port}/"


class BrowserOpeningServer(uvicorn.Server):
    """待ち受けを開始できたときだけ、ブラウザを開くサーバ。"""

    def __init__(self, config: uvicorn.Config, url: str | None) -> None:
        super().__init__(config)
        # None ならブラウザを開かない。
        self.url = url

    async def startup(self, sockets=None) -> None:
        await super().startup(sockets=sockets)
        # ポート使用中などで起動できなければ、別のサーバの画面を開かない。
        if self.started and self.url:
            # ブラウザの起動待ちでリクエスト処理を止めない。
            threading.Thread(
                target=webbrowser.open,
                args=(self.url,),
                daemon=True,
            ).start()


def build_server(host: str, port: int, *, open_browser: bool) -> BrowserOpeningServer:
    """ModelForge の API と UI を配信するサーバを組み立てる。"""
    config = uvicorn.Config(
        "modelforge.api.app:create_app",
        factory=True,
        host=host,
        port=port,
    )
    url = browser_url(host, port) if open_browser else None
    return BrowserOpeningServer(config, url)


def run_server(host: str, port: int, *, open_browser: bool) -> int:
    """サーバを停止まで実行し、終了コードを返す。"""
    server = build_server(host, port, open_browser=open_browser)
    try:
        server.run()
    except KeyboardInterrupt:
        # Ctrl+C は正常な停止として扱う。
        pass
    # 一度も待ち受けできなかった場合は失敗にする。
    return 0 if server.started else _STARTUP_FAILURE
