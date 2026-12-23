"""初回セットアップとモデル一覧 API のテスト。実ダウンロードはしない。"""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from modelforge.api.app import create_app


class SetupDownloadApiTests(unittest.TestCase):
    """ライセンス未同意の取得を拒否し、一覧を返す。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(create_app())

    def test_index_uses_new_gui(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("画像生成", response.text)
        self.assertIn("モデルダウンロード", response.text)
        self.assertIn("モデルファイルのパス", response.text)
        self.assertIn("GGUF ファイルのパス", response.text)
        self.assertIn("downloadProgressBar", response.text)
        self.assertIn("imageProgressBar", response.text)
        self.assertIn("threedProgressBar", response.text)
        self.assertIn("trainProgressBar", response.text)
        self.assertIn("allowDisabled", response.text)
        self.assertNotIn("userbox", response.text)
        self.assertNotIn(">admin<", response.text)

    def test_setup_and_registry(self) -> None:
        setup = self.client.get("/api/setup")
        self.assertEqual(setup.status_code, 200)
        body = setup.json()
        self.assertIn("first_launch", body)
        ids = {item["id"] for item in body["models"]}
        self.assertIn("hunyuan3d-2mv", ids)
        registry = self.client.get("/api/models/registry")
        self.assertEqual(registry.status_code, 200)

    def test_download_requires_license(self) -> None:
        response = self.client.post(
            "/api/models/hunyuan3d-2mv/download",
            json={"accept_license": False, "allow_disabled": True},
        )
        self.assertEqual(response.status_code, 400)
        self.assertTrue(response.json()["detail"])

    def test_disabled_model_needs_allow_flag(self) -> None:
        response = self.client.post(
            "/api/models/stable-fast-3d/download",
            json={"accept_license": True, "allow_disabled": False},
        )
        self.assertEqual(response.status_code, 400)
        detail = response.json()["detail"]
        self.assertIn("stable-fast-3d", detail)
        self.assertIn("無効", detail)
        self.assertNotIn("--allow-disabled", detail)

    def test_logs_endpoint(self) -> None:
        response = self.client.get("/api/logs")
        self.assertEqual(response.status_code, 200)
        self.assertIn("prompts", response.json())


if __name__ == "__main__":
    unittest.main()
