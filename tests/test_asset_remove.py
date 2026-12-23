"""生成アセットの除外と削除の回帰テスト。"""

from __future__ import annotations

import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from modelforge.api.app import create_app
from modelforge.config import load_config
from modelforge.db.store import Database, new_id, utc_now
from tests.samples import write_solid_png

_ROOT = Path(__file__).resolve().parents[1]


class AssetRemoveApiTests(unittest.TestCase):
    """除外は戻せて、削除はファイルと参照を外すことを確認する。"""

    def setUp(self) -> None:
        self.client = TestClient(create_app())
        config = load_config(_ROOT)
        self.db = Database(config.image.db_path)
        self.path = config.storage.outputs / "test_asset_remove" / f"{new_id('asset')}.png"
        write_solid_png(self.path)
        self.result_id = self._insert_result(self.path)

    def _insert_result(self, path: Path) -> str:
        """生成済みの結果を 1 件作る。"""
        job_id = new_id("job")
        result_id = new_id("result")
        self.db.insert_job(job_id, "image", "test", {})
        self.db.execute(
            """
            INSERT INTO generation_results (
                result_id, job_id, image_path, metadata_json, approved, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (result_id, job_id, str(path), '{"seed": 7}', None, utc_now()),
        )
        return result_id

    def _listed(self, excluded: bool = False) -> set[str]:
        """一覧に出る result_id を返す。"""
        response = self.client.get(f"/api/image/results?limit=100&excluded={excluded}")
        return {item["result_id"] for item in response.json()["results"]}

    def _exclude(self, excluded: bool) -> None:
        response = self.client.post(
            f"/api/image/results/{self.result_id}/exclude", json={"excluded": excluded}
        )
        self.assertEqual(response.status_code, 200, response.text)

    def test_exclude_hides_and_restores_without_touching_file(self) -> None:
        self._exclude(True)
        self.assertNotIn(self.result_id, self._listed())
        self.assertIn(self.result_id, self._listed(excluded=True))
        self.assertTrue(self.path.is_file())
        self._exclude(False)
        self.assertIn(self.result_id, self._listed())
        # 目印以外の生成情報は残る。
        detail = self.client.get(f"/api/image/results/{self.result_id}").json()
        self.assertEqual(detail["metadata"]["seed"], 7)

    def test_delete_removes_file_result_and_reference(self) -> None:
        character = self.client.post("/api/characters", json={"name": "asset"}).json()
        character_id = character["character_id"]
        self.client.post(
            f"/api/characters/{character_id}/references",
            json={"image_path": str(self.path), "view_id": "front", "approved": True},
        )
        response = self.client.delete(f"/api/image/results/{self.result_id}")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["removed_references"], 1)
        self.assertFalse(self.path.exists())
        self.assertNotIn(self.result_id, self._listed())
        profile = self.client.get(f"/api/characters/{character_id}").json()
        self.assertFalse(any(item["approved"] for item in profile["reference_images"]))

    def test_delete_refuses_file_outside_allowed_roots(self) -> None:
        outside = _ROOT / "README.md"
        result_id = self._insert_result(outside)
        response = self.client.delete(f"/api/image/results/{result_id}")
        self.assertEqual(response.status_code, 400)
        self.assertTrue(outside.is_file())
        self.db.execute("DELETE FROM generation_results WHERE result_id = ?", (result_id,))


if __name__ == "__main__":
    unittest.main()
