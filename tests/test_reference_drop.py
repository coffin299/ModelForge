"""生成アセットを参照画像へ置き、3D 入力に使えることの回帰テスト。"""

from __future__ import annotations

import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from modelforge.api.app import create_app
from modelforge.config import load_config
from tests.samples import write_solid_png

_ROOT = Path(__file__).resolve().parents[1]


class ReferenceDropApiTests(unittest.TestCase):
    """枠への置き換えと解除を API で確認する。"""

    def setUp(self) -> None:
        self.client = TestClient(create_app())
        folder = load_config(_ROOT).storage.outputs / "test_reference_drop"
        self.first = folder / "first.png"
        self.second = folder / "second.png"
        write_solid_png(self.first, 64, 64)
        write_solid_png(self.second, 96, 96)
        created = self.client.post("/api/characters", json={"name": "drop"}).json()
        self.character_id = created["character_id"]

    def _place(self, path: Path, view_id: str, approved: bool = True) -> None:
        """画面のドロップと同じ内容で参照を保存する。"""
        response = self.client.post(
            f"/api/characters/{self.character_id}/references",
            json={
                "image_path": str(path),
                "view_id": view_id,
                "approved": approved,
                "replace": approved,
            },
        )
        self.assertEqual(response.status_code, 200, response.text)

    def _approved(self) -> list[tuple[str, str]]:
        """承認中の方向とファイル名を返す。"""
        profile = self.client.get(f"/api/characters/{self.character_id}").json()
        return [
            (item["view_id"], Path(item["image_path"]).name)
            for item in profile["reference_images"]
            if item["approved"]
        ]

    def test_drop_replaces_same_direction_including_alias(self) -> None:
        self._place(self.first, "left")
        self._place(self.second, "left_side")
        self.assertEqual(self._approved(), [("left_side", "second.png")])

    def test_dropping_back_the_old_image_restores_it(self) -> None:
        self._place(self.first, "front")
        self._place(self.second, "front")
        self._place(self.first, "front")
        self.assertEqual(self._approved(), [("front", "first.png")])

    def test_remove_keeps_image_and_drops_from_3d_input(self) -> None:
        self._place(self.first, "front")
        self._place(self.first, "front", approved=False)
        self.assertEqual(self._approved(), [])
        self.assertTrue(self.first.is_file())

    def test_placed_image_is_used_for_3d_input(self) -> None:
        self._place(self.first, "front")
        self._place(self.second, "front")
        report = self.client.post(
            "/api/threed/inputs/prepare", json={"character_id": self.character_id}
        ).json()
        self.assertEqual(Path(report["views"]["front"]["source"]).name, "second.png")


class AssetLayoutTests(unittest.TestCase):
    """3D プレビューと生成アセットの配置を確認する。"""

    def test_preview_lives_on_3d_page_and_assets_on_image_page(self) -> None:
        html = (_ROOT / "modelforge" / "web" / "index.html").read_text(encoding="utf-8")
        image_page = html.split('id="page-image"', 1)[1].split('id="page-threed"', 1)[0]
        threed_page = html.split('id="page-threed"', 1)[1].split('id="page-blender"', 1)[0]
        for marker in ('id="previewStrip"', 'id="referenceThumbs"'):
            self.assertIn(marker, image_page)
        for marker in ('id="viewer"', 'id="previewTabs"', 'id="threedReferenceThumbs"'):
            self.assertIn(marker, threed_page)
            self.assertNotIn(marker, image_page)


if __name__ == "__main__":
    unittest.main()
