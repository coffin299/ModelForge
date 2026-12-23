"""GUI 環境変数保存の回帰。実トークンは使わない。"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from modelforge.api.app import create_app
from modelforge.auth import get_hf_token
from modelforge.config import load_config
from modelforge.env_settings import public_env_status, save_env_settings
from modelforge.errors import ConfigError

_ROOT = Path(__file__).resolve().parents[1]


class EnvSettingsTests(unittest.TestCase):
    """許可キーの保存と秘密値の非返却。"""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.env_path = Path(self.temp.name) / ".env"
        self.env_patch = patch.dict(
            os.environ,
            {"MODELFORGE_ENV_FILE": str(self.env_path)},
            clear=False,
        )
        self.env_patch.start()
        self._previous_hf = os.environ.get("HF_TOKEN")
        os.environ.pop("HF_TOKEN", None)
        os.environ.pop("HUGGINGFACE_HUB_TOKEN", None)
        self.config = load_config(_ROOT)

    def tearDown(self) -> None:
        if self._previous_hf is None:
            os.environ.pop("HF_TOKEN", None)
        else:
            os.environ["HF_TOKEN"] = self._previous_hf
        self.env_patch.stop()
        self.temp.cleanup()

    def test_save_hf_token_without_echoing_secret(self) -> None:
        saved = save_env_settings(self.config, {"HF_TOKEN": "hf_test_token_value"})
        self.assertTrue(saved["hf_token_set"])
        field = next(item for item in saved["fields"] if item["key"] == "HF_TOKEN")
        self.assertTrue(field["set"])
        self.assertEqual(field["value"], "")
        self.assertNotIn("hf_test_token_value", str(saved))
        self.assertEqual(get_hf_token(), "hf_test_token_value")
        text = self.env_path.read_text(encoding="utf-8")
        self.assertIn("HF_TOKEN=hf_test_token_value", text)

    def test_blank_secret_does_not_clear_existing(self) -> None:
        save_env_settings(self.config, {"HF_TOKEN": "keep-me"})
        saved = save_env_settings(self.config, {"HF_TOKEN": ""})
        field = next(item for item in saved["fields"] if item["key"] == "HF_TOKEN")
        self.assertTrue(field["set"])
        self.assertEqual(get_hf_token(), "keep-me")

    def test_unknown_key_is_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            save_env_settings(self.config, {"PATH": "/tmp"})

    def test_existing_comments_are_preserved(self) -> None:
        self.env_path.write_text("# keep-me\nMODELFORGE_DEBUG=false\n", encoding="utf-8")
        save_env_settings(self.config, {"HF_TOKEN": "abc"})
        text = self.env_path.read_text(encoding="utf-8")
        self.assertIn("# keep-me", text)
        self.assertIn("MODELFORGE_DEBUG=false", text)
        self.assertIn("HF_TOKEN=abc", text)

    def test_public_status_hides_file_secret(self) -> None:
        self.env_path.write_text("HF_TOKEN=hidden-secret\n", encoding="utf-8")
        status = public_env_status(self.config)
        self.assertNotIn("hidden-secret", str(status))


class EnvApiTests(unittest.TestCase):
    """環境変数 API と初回画面。"""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.env_path = Path(self.temp.name) / ".env"
        self.env_patch = patch.dict(
            os.environ,
            {"MODELFORGE_ENV_FILE": str(self.env_path)},
            clear=False,
        )
        self.env_patch.start()
        self._previous_hf = os.environ.get("HF_TOKEN")
        os.environ.pop("HF_TOKEN", None)
        os.environ.pop("HUGGINGFACE_HUB_TOKEN", None)
        self.client = TestClient(create_app())

    def tearDown(self) -> None:
        if self._previous_hf is None:
            os.environ.pop("HF_TOKEN", None)
        else:
            os.environ["HF_TOKEN"] = self._previous_hf
        self.env_patch.stop()
        self.temp.cleanup()

    def test_env_api_roundtrip_and_index(self) -> None:
        index = self.client.get("/")
        self.assertEqual(index.status_code, 200)
        self.assertIn("初回の環境設定", index.text)
        self.assertIn("settingsEnvFields", index.text)
        self.assertIn("downloadHfToken", index.text)
        self.assertIn("modelforge-env-csrf", index.text)
        csrf = index.text.split('name="modelforge-env-csrf" content="', 1)[1].split('"', 1)[0]
        headers = {"X-ModelForge-Env-Csrf": csrf}
        empty = self.client.get("/api/env")
        self.assertEqual(empty.status_code, 200)
        self.assertFalse(empty.json()["hf_token_set"])
        saved = self.client.put(
            "/api/env",
            json={"values": {"HF_TOKEN": "api-secret"}},
            headers=headers,
        )
        self.assertEqual(saved.status_code, 200)
        self.assertTrue(saved.json()["hf_token_set"])
        self.assertNotIn("api-secret", saved.text)
        loaded = self.client.get("/api/env")
        self.assertNotIn("api-secret", loaded.text)
        denied = self.client.put(
            "/api/env",
            json={"values": {"NOT_ALLOWED": "x"}},
            headers=headers,
        )
        self.assertEqual(denied.status_code, 400)
        setup = self.client.get("/api/setup")
        self.assertTrue(setup.json()["hf_token_set"])


if __name__ == "__main__":
    unittest.main()
