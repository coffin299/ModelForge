"""3D 生成、Export、Blender 連携の Mock テスト。"""

from __future__ import annotations

import asyncio
import unittest
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

from modelforge.api.app import create_app
from modelforge.blender.discover import discover_blender
from modelforge.blender.service import BlenderService
from modelforge.character.service import CharacterService
from modelforge.config import load_config
from modelforge.db.store import Database
from modelforge.gpu.manager import GpuResourceManager
from modelforge.image.pngutil import write_solid_png
from modelforge.storage import ensure_storage_dirs
from modelforge.threed.export import DEFAULT_EXPORT_SETTINGS, MeshExporter
from modelforge.threed.generation import ThreeDGenerationManager
from modelforge.threed.inputs import ThreeDInputProcessor
from modelforge.threed.meshutil import inspect_mesh, write_cube_fbx, write_cube_glb
from modelforge.threed.providers.mock import MockThreeDProvider

_ROOT = Path(__file__).resolve().parents[1]


class MeshUtilTests(unittest.TestCase):
    """最小メッシュの書き出しと検査。"""

    def test_glb_and_fbx_roundtrip_stats(self) -> None:
        glb = _ROOT / "runtime" / "test_cube.glb"
        fbx = _ROOT / "runtime" / "test_cube.fbx"
        write_cube_glb(glb)
        write_cube_fbx(fbx)
        glb_stats = inspect_mesh(glb)
        fbx_stats = inspect_mesh(fbx)
        self.assertTrue(glb_stats["has_mesh"])
        self.assertEqual(glb_stats["vertex_count"], 8)
        self.assertTrue(fbx_stats["has_mesh"])
        self.assertEqual(fbx_stats["vertex_count"], 8)


class InputProcessorTests(unittest.TestCase):
    """方向別抽出と検証。"""

    def setUp(self) -> None:
        self.config = load_config(_ROOT)
        ensure_storage_dirs(self.config)
        self.db = Database(self.config.storage.runtime / "test_threed.sqlite3")
        self.characters = CharacterService(self.db, self.config)
        self.processor = ThreeDInputProcessor(self.config, self.characters)

    def test_prepare_does_not_overwrite_source(self) -> None:
        source = self.config.storage.generated / "front_src.png"
        write_solid_png(source, 64, 64)
        before = source.read_bytes()
        report = self.processor.prepare(
            {"front": str(source), "left": str(source), "right": str(source), "back": str(source)},
            None,
            "job_input",
        )
        self.assertEqual(source.read_bytes(), before)
        self.assertTrue(Path(report["views"]["front"]["original"]).is_file())
        mapped = self.processor.hunyuan_views(report)
        self.assertEqual(set(mapped), {"front", "left", "right", "back"})
        self.assertNotIn("three_quarter", mapped)

    def test_missing_views_are_warned(self) -> None:
        source = self.config.storage.generated / "only_front.png"
        write_solid_png(source, 64, 64)
        report = self.processor.prepare({"front": str(source)}, None, "job_missing")
        self.assertIn("left", report["missing"])
        self.assertTrue(report["warnings"])


class ThreeDFlowTests(unittest.TestCase):
    """Mock 生成、Artifact、Export、再取り込み。"""

    def setUp(self) -> None:
        self.config = load_config(_ROOT)
        ensure_storage_dirs(self.config)
        self.db = Database(self.config.storage.runtime / "test_threed_flow.sqlite3")
        self.characters = CharacterService(self.db, self.config)
        self.gpu = GpuResourceManager(allow_unknown=True)
        self.manager = ThreeDGenerationManager(
            self.config,
            self.db,
            self.gpu,
            self.characters,
        )
        self.front = self.config.storage.generated / "td_front.png"
        write_solid_png(self.front, 64, 64)

    def _views(self) -> dict[str, str]:
        colors = {
            "front": (220, 40, 40),
            "left": (40, 220, 40),
            "right": (40, 40, 220),
            "back": (220, 220, 40),
        }
        views = {}
        for name, color in colors.items():
            path = self.config.storage.generated / f"td_{name}.png"
            # 方向ごとに別ハッシュの画像を用意する。
            write_solid_png(path, 64, 64, color)
            views[name] = str(path)
        return views

    def test_mock_job_registers_original_artifacts(self) -> None:
        job = asyncio.run(
            self.manager.generate_now(
                {"provider_id": "mock", "views": self._views()}
            )
        )
        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["review_status"], "pending")
        types = {item["artifact_type"] for item in job["artifacts"]}
        self.assertIn("glb", types)
        self.assertIn("fbx", types)
        original = Path(job["artifacts"][0]["file_path"])
        self.assertTrue(original.is_file())

    def test_review_does_not_delete_original(self) -> None:
        job = asyncio.run(
            self.manager.generate_now(
                {"provider_id": "mock", "views": self._views()}
            )
        )
        reviewed = self.manager.review(job["job_id"], "approve")
        self.assertEqual(reviewed["review_status"], "approved")
        self.assertTrue(Path(job["artifacts"][0]["file_path"]).is_file())

    def test_export_and_reimport_keeps_source(self) -> None:
        job = asyncio.run(
            self.manager.generate_now(
                {"provider_id": "mock", "views": self._views()}
            )
        )
        glb = next(item for item in job["artifacts"] if item["artifact_type"] == "glb")
        source = Path(glb["file_path"])
        before = source.read_bytes()
        exported = self.manager.export_artifact(glb["artifact_id"], "glb")
        self.assertTrue(Path(exported["artifact"]["file_path"]).is_file())
        blender = BlenderService(self.config, self.db, self.manager.artifacts)
        imported = blender.reimport(
            glb["file_path"],
            None,
            glb["artifact_id"],
            job["job_id"],
        )
        self.assertEqual(source.read_bytes(), before)
        self.assertNotEqual(imported["artifact"]["artifact_id"], glb["artifact_id"])
        self.assertEqual(imported["artifact"]["source_artifact_id"], glb["artifact_id"])

    def test_fbx_export_settings_defaults(self) -> None:
        self.assertEqual(DEFAULT_EXPORT_SETTINGS["up_axis"], "Y")
        exporter = MeshExporter(self.config)
        source = self.config.storage.runtime / "export_src.fbx"
        write_cube_fbx(source)
        output = self.config.storage.runtime / f"Character_FBX_{uuid4().hex[:8]}"
        manifest = exporter.export_package(source, output, "fbx")
        self.assertTrue(Path(manifest["output"]).is_file())
        self.assertEqual(manifest["textures"], [])

    def test_hunyuan_unavailable_without_worker(self) -> None:
        provider = self.manager.router.create("hunyuan3d-2mv")
        status = asyncio.run(provider.get_status())
        if not status.get("available"):
            self.assertFalse(status["available"])
            with self.assertRaises(Exception):
                asyncio.run(
                    self.manager.generate_now(
                        {
                            "provider_id": "hunyuan3d-2mv",
                            "views": self._views(),
                        }
                    )
                )


class ProviderInterfaceTests(unittest.TestCase):
    """Mock Provider が共通インターフェースを満たす。"""

    def test_mock_capabilities(self) -> None:
        provider = MockThreeDProvider(_ROOT / "runtime" / "mock3d")
        caps = asyncio.run(provider.get_capabilities())
        self.assertTrue(caps["multiview"])
        models = asyncio.run(provider.list_models())
        self.assertEqual(models[0]["model_id"], "mock-3d")


class BlenderDiscoveryTests(unittest.TestCase):
    """Blender 検出。未導入なら available は偽。"""

    def test_discover_returns_structure(self) -> None:
        status = discover_blender()
        self.assertIn("available", status)
        self.assertIn("detail", status)


@unittest.skipUnless(discover_blender().get("available"), "Blender is not installed")
class BlenderIntegrationTests(unittest.TestCase):
    """Blender がある環境だけ Import / Export を確認する。"""

    def test_background_convert_fbx(self) -> None:
        config = load_config(_ROOT)
        source = config.storage.runtime / "blender_src.glb"
        write_cube_glb(source)
        exporter = MeshExporter(config)
        output = config.storage.runtime / f"blender_fbx_out_{uuid4().hex[:8]}"
        manifest = exporter.export_package(source, output, "fbx")
        self.assertTrue(Path(manifest["output"]).is_file())
        self.assertTrue(manifest["stats"]["has_mesh"])
        self.assertGreater(int(manifest["stats"]["vertex_count"] or 0), 0)


class ThreeDApiTests(unittest.TestCase):
    """API 経由の Mock 生成。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(create_app())
        cls.views = {}
        colors = {
            "front": (200, 30, 30),
            "left": (30, 200, 30),
            "right": (30, 30, 200),
            "back": (200, 200, 30),
        }
        for name, color in colors.items():
            path = _ROOT / "generated" / f"api_{name}.png"
            write_solid_png(path, 64, 64, color)
            cls.views[name] = str(path)

    def test_mock_generate_and_preview_file(self) -> None:
        providers = self.client.get("/api/threed/providers")
        self.assertEqual(providers.status_code, 200)
        created = self.client.post(
            "/api/threed/jobs",
            json={
                "provider_id": "mock",
                "views": dict(self.views),
            },
        )
        self.assertEqual(created.status_code, 200)
        job = created.json()
        self.assertEqual(job["status"], "completed")
        artifact_id = job["artifacts"][0]["artifact_id"]
        file_response = self.client.get(f"/api/threed/artifacts/{artifact_id}/file")
        self.assertEqual(file_response.status_code, 200)
        blender = self.client.get("/api/blender/status")
        self.assertEqual(blender.status_code, 200)


if __name__ == "__main__":
    unittest.main()
