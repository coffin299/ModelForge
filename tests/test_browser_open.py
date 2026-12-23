"""起動後のブラウザ自動表示。実ブラウザは開かない。"""

from __future__ import annotations

import socket
import threading
import unittest
from unittest.mock import patch

from modelforge.cli import build_parser
from modelforge.server import browser_url, build_server


def _free_port() -> int:
    """空いているループバックのポートを返す。"""
    with socket.socket() as probe:
        # 0 を指定すると OS が空きポートを割り当てる。
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _serve_in_thread(server) -> threading.Thread:
    """サーバを別スレッドで動かす。起動失敗の終了は握りつぶす。"""

    def target() -> None:
        try:
            server.run()
        except SystemExit:
            # ポート使用中は uvicorn が終了を要求する。
            pass

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread


class BrowserOpenTests(unittest.TestCase):
    """既定ブラウザを開く条件と URL。"""

    def test_url_uses_loopback_for_wildcard_binds(self) -> None:
        self.assertEqual(browser_url("127.0.0.1", 8765), "http://127.0.0.1:8765/")
        self.assertEqual(browser_url("0.0.0.0", 8765), "http://127.0.0.1:8765/")
        self.assertEqual(browser_url("::", 8765), "http://[::1]:8765/")

    def test_no_browser_flag(self) -> None:
        parser = build_parser()
        self.assertFalse(parser.parse_args(["serve"]).no_browser)
        self.assertTrue(parser.parse_args(["serve", "--no-browser"]).no_browser)
        self.assertIsNone(build_server("127.0.0.1", 8765, open_browser=False).url)

    def test_browser_opens_after_server_starts(self) -> None:
        port = _free_port()
        opened = threading.Event()
        urls: list[str] = []

        def fake_open(url: str) -> bool:
            urls.append(url)
            opened.set()
            return True

        with patch("modelforge.server.webbrowser.open", fake_open):
            server = build_server("127.0.0.1", port, open_browser=True)
            thread = _serve_in_thread(server)
            self.assertTrue(opened.wait(20))
            # 開いた時点で、そのポートへ接続できる。
            with socket.create_connection(("127.0.0.1", port), timeout=5):
                pass
            server.should_exit = True
            thread.join(20)
        self.assertEqual(urls, [f"http://127.0.0.1:{port}/"])

    def test_browser_stays_closed_when_port_is_busy(self) -> None:
        with socket.socket() as busy:
            busy.bind(("127.0.0.1", 0))
            busy.listen()
            port = busy.getsockname()[1]
            with patch("modelforge.server.webbrowser.open") as fake_open:
                server = build_server("127.0.0.1", port, open_browser=True)
                thread = _serve_in_thread(server)
                thread.join(20)
        self.assertFalse(server.started)
        fake_open.assert_not_called()


if __name__ == "__main__":
    unittest.main()
