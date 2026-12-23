"""HTTP ダウンロードの再開と検証テスト。"""

from __future__ import annotations

import hashlib
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from modelforge.download.http import download_http
from modelforge.download.verify import verify_file
from modelforge.registry import ModelFile

# テスト用の小さな本文。巨大ファイルは使わない。
_PAYLOAD = b"modelforge-http-fixture-0123456789"


class _RangeHandler(BaseHTTPRequestHandler):
    """Range 再開に応答する簡易サーバ。"""

    def do_GET(self) -> None:  # noqa: N802 - http.server の既定名
        range_header = self.headers.get("Range")
        if range_header and range_header.startswith("bytes="):
            start_text = range_header.split("=", 1)[1].split("-", 1)[0]
            start = int(start_text or "0")
            body = _PAYLOAD[start:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(_PAYLOAD) - 1}/{len(_PAYLOAD)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(_PAYLOAD)))
        self.end_headers()
        self.wfile.write(_PAYLOAD)

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        # テスト出力を静かにする。
        return


class HttpDownloadTests(unittest.TestCase):
    """ローカル HTTP サーバで取得と再開を確認する。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        host, port = cls.server.server_address
        cls.url = f"http://{host}:{port}/fixture.bin"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_download_and_verify(self) -> None:
        """通常取得したファイルが検証を通る。"""
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "fixture.bin"
            download_http(
                self.url,
                destination,
                timeout_seconds=5,
                retries=2,
                partial_suffix=".part",
            )
            spec = ModelFile(
                filename="fixture.bin",
                destination="models/fixture.bin",
                size_bytes=len(_PAYLOAD),
                sha256=hashlib.sha256(_PAYLOAD).hexdigest(),
            )
            verify_file(destination, spec)

    def test_download_reports_progress(self) -> None:
        """取得中のバイト進捗がコールバックへ届く。"""
        events: list[dict] = []
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "fixture.bin"
            download_http(
                self.url,
                destination,
                timeout_seconds=5,
                retries=2,
                partial_suffix=".part",
                on_progress=events.append,
            )
        self.assertTrue(events)
        self.assertEqual(events[-1]["downloaded_bytes"], len(_PAYLOAD))
        self.assertEqual(events[-1]["total_bytes"], len(_PAYLOAD))
        self.assertEqual(events[-1]["file_ratio"], 1.0)

    def test_resume_partial_file(self) -> None:
        """途中ファイルがあれば Range で再開できる。"""
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "fixture.bin"
            partial = Path(tmp) / "fixture.bin.part"
            partial.write_bytes(_PAYLOAD[:10])
            download_http(
                self.url,
                destination,
                timeout_seconds=5,
                retries=2,
                partial_suffix=".part",
            )
            self.assertEqual(destination.read_bytes(), _PAYLOAD)
            self.assertFalse(partial.exists())


if __name__ == "__main__":
    unittest.main()
