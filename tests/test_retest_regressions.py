"""再テスト Issue #7〜#12 の回帰。実モデルは使わない。"""

from __future__ import annotations

import asyncio
import json
import os
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from modelforge.api.app import create_app
from modelforge.blender.service import BlenderService
from modelforge.character.service import CharacterService
from modelforge.config import load_config
from modelforge.db.store import Database
from modelforge.errors import BlenderError, GpuError, PromptError, StorageError, ThreeDError
from modelforge.gpu.manager import GpuResourceManager, GpuSnapshot
from modelforge.gpu.residency import ModelResidencyController
from modelforge.image.generation import GenerationManager
from modelforge.image.pngutil import inspect_png, write_solid_png
from modelforge.image.providers.comfyui import ComfyUIImageProvider
from modelforge.image.scan import scan_models
from modelforge.lora.service import LoraService
from modelforge.multiview.service import MultiViewService
from modelforge.prompt.composer import PromptComposer
from modelforge.prompt.schema import validate_prompt_payload
from modelforge.storage import ensure_storage_dirs, resolve_user_path, safe_storage_id
from modelforge.threed.export import MeshExporter
from modelforge.threed.generation import ThreeDGenerationManager
from modelforge.threed.inputs import inspect_image
from modelforge.threed.meshutil import inspect_mesh, write_cube_fbx, write_cube_glb

_ROOT = Path(__file__).resolve().parents[1]


def _valid_payload() -> dict:
    """検証を通る最小 Planner JSON。"""
    views = {}
    for view_id in ("front", "left", "right", "back", "three_quarter", "face_closeup"):
        views[view_id] = {
            "description": view_id,
            "positive_prompt": f"{view_id} view",
            "negative_prompt": "low quality",
        }
    return {
        "character_identity": {
            "name": "",
            "species": "unknown",
            "body_description": "unknown",
            "hair": "unknown",
            "eyes": "unknown",
            "face": "unknown",
            "outfit": "unknown",
            "accessories": [],
            "distinctive_features": [],
            "asymmetry": [],
            "unknown_features": [],
        },
        "global_generation_settings": {
            "style": "sheet",
            "background": "plain",
            "lighting": "even",
            "camera": "front",
            "pose": "stand",
            "consistency_rules": ["same"],
        },
        "views": views,
        "validation_checklist": ["ok"],
        "uncertainties": [],
        "warnings": [],
    }


class RetestGpuTests(unittest.TestCase):
    """#7 GPU、学習ロック、factory、キャンセル。"""

    def setUp(self) -> None:
        self.config = load_config(_ROOT)
        ensure_storage_dirs(self.config)
        self.db = Database(self.config.storage.runtime / f"retest7_{uuid4().hex}.sqlite3")
        self.gpu = GpuResourceManager(allow_unknown=True)
        self.loras = LoraService(self.db, self.config)

    def test_release_requires_token(self) -> None:
        token = self.gpu.acquire("image")
        with self.assertRaises(GpuError):
            self.gpu.release("image")
        self.assertEqual(self.gpu.active_role, "image")
        self.gpu.release("image", token)

    def test_unused_factory_does_not_halt_image(self) -> None:
        residency = ModelResidencyController(self.gpu, eject_after_use=True, settle_ms=0)

        class BrokenLlama:
            async def unload_model(self) -> dict:
                return {"ejected": False, "warning": "no unload api"}

        residency.register_backend("llm", lambda: BrokenLlama())
        asyncio.run(residency.prepare("image"))
        asyncio.run(residency.finish("image"))
        self.assertFalse(residency.status()["halted"])

    def test_training_api_releases_lock(self) -> None:
        image = self.config.storage.datasets / f"retest_{uuid4().hex}.png"
        write_solid_png(image, 64, 64)
        client = TestClient(create_app())
        dataset = client.post(
            "/api/datasets",
            json={"image_paths": [str(image)]},
        )
        self.assertEqual(dataset.status_code, 200)
        started = client.post(
            "/api/loras/training",
            json={"dataset_id": dataset.json()["dataset_id"], "mock": True},
        )
        self.assertEqual(started.status_code, 200)
        job_id = started.json()["job_id"]
        status = "queued"
        for _ in range(40):
            current = client.get(f"/api/loras/training/{job_id}")
            status = current.json()["status"]
            if status in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.1)
        self.assertEqual(status, "completed")
        gpu = client.get("/api/gpu/status")
        self.assertIsNone(gpu.json().get("active_role"))

    def test_snapshot_parse_error_is_safe(self) -> None:
        gpu = GpuResourceManager(allow_unknown=True)
        with patch("modelforge.gpu.manager.shutil.which", return_value="nvidia-smi"):
            with patch("modelforge.gpu.manager.subprocess.run") as mocked:
                mocked.return_value.stdout = ""
                mocked.return_value.returncode = 0
                snapshot = gpu.snapshot()
        self.assertFalse(snapshot.available)
        self.assertEqual(snapshot.source, "parse_error")

    def test_vram_unchanged_is_not_ejected(self) -> None:
        gpu = GpuResourceManager(allow_unknown=True)
        residency = ModelResidencyController(gpu, eject_after_use=True, settle_ms=0)

        class Realish:
            async def unload_model(self) -> dict:
                return {"provider_id": "forge", "ejected": True}

        snapshots = [
            GpuSnapshot(True, "gpu", 8000, 4000, 4000, "nvidia-smi"),
            GpuSnapshot(True, "gpu", 8000, 4000, 4000, "nvidia-smi"),
            GpuSnapshot(True, "gpu", 8000, 4000, 4000, "nvidia-smi"),
        ]

        def fake_snapshot() -> GpuSnapshot:
            return snapshots.pop(0) if snapshots else GpuSnapshot(
                True, "gpu", 8000, 4000, 4000, "nvidia-smi"
            )

        gpu.snapshot = fake_snapshot  # type: ignore[method-assign]
        residency.remember("image", Realish())
        residency._loaded_used_mb["image"] = 4000
        with self.assertRaises(GpuError):
            asyncio.run(residency.finish("image", Realish()))


class RetestApprovalTests(unittest.TestCase):
    """#8 承認ゲート。"""

    def setUp(self) -> None:
        self.config = load_config(_ROOT)
        ensure_storage_dirs(self.config)
        self.db = Database(self.config.storage.runtime / f"retest8_{uuid4().hex}.sqlite3")
        self.characters = CharacterService(self.db, self.config)
        self.loras = LoraService(self.db, self.config)
        self.gpu = GpuResourceManager(allow_unknown=True)
        self.generation = GenerationManager(
            self.config,
            self.db,
            self.gpu,
            self.characters,
            self.loras,
        )
        self.multi = MultiViewService(self.db, self.generation, self.characters)

    def test_reject_unapproves_reference(self) -> None:
        profile = self.characters.create("Reject")
        session = self.multi.create_session(profile["character_id"])
        generated = asyncio.run(
            self.multi.generate_next(
                session["session_id"],
                {"provider_id": "mock", "positive_prompt": "hero"},
            )
        )
        self.multi.approve(generated["result_id"], True)
        refs = self.characters.list_references(profile["character_id"])
        self.assertTrue(any(item.get("approved") for item in refs))
        self.multi.approve(generated["result_id"], False)
        refs = self.characters.list_references(profile["character_id"])
        self.assertFalse(any(item.get("approved") for item in refs))
        self.multi.reopen_rejected(generated["result_id"])

    def test_duplicate_approve_does_not_duplicate_reference(self) -> None:
        profile = self.characters.create("Dup")
        session = self.multi.create_session(profile["character_id"])
        generated = asyncio.run(
            self.multi.generate_next(
                session["session_id"],
                {"provider_id": "mock", "positive_prompt": "hero"},
            )
        )
        self.multi.approve(generated["result_id"], True)
        self.multi.approve(generated["result_id"], True)
        refs = self.characters.list_references(profile["character_id"])
        self.assertEqual(len(refs), 1)

    def test_second_view_with_unsupported_provider_path(self) -> None:
        profile = self.characters.create("ForgeGate")
        session = self.multi.create_session(profile["character_id"])
        first = asyncio.run(
            self.multi.generate_next(
                session["session_id"],
                {"provider_id": "mock", "positive_prompt": "hero"},
            )
        )
        self.multi.approve(first["result_id"], True)
        second = asyncio.run(
            self.multi.generate_next(
                session["session_id"],
                {"provider_id": "mock", "positive_prompt": "hero"},
            )
        )
        self.assertTrue(second["result_id"])

    def test_truncated_png_is_rejected(self) -> None:
        path = self.config.storage.generated / f"trunc_{uuid4().hex}.png"
        write_solid_png(path, 64, 64)
        data = path.read_bytes()
        path.write_bytes(data[:40])
        self.assertFalse(inspect_png(path.read_bytes())["ok"])
        self.assertFalse(inspect_image(path)["ok"])

    def test_missing_character_session_is_rejected(self) -> None:
        with self.assertRaises(StorageError):
            self.multi.create_session("missing-character")


class RetestLockTests(unittest.TestCase):
    """#9 Identity Lock と schema。"""

    def setUp(self) -> None:
        self.config = load_config(_ROOT)
        ensure_storage_dirs(self.config)
        self.db = Database(self.config.storage.runtime / f"retest9_{uuid4().hex}.sqlite3")
        self.characters = CharacterService(self.db, self.config)
        self.loras = LoraService(self.db, self.config)
        self.gpu = GpuResourceManager(allow_unknown=True)
        self.generation = GenerationManager(
            self.config,
            self.db,
            self.gpu,
            self.characters,
            self.loras,
        )

    def test_session_character_id_is_inherited(self) -> None:
        profile = self.characters.create("Inherit")
        self.characters.set_locks(profile["character_id"], {"hair_color": "teal hair"})
        multi = MultiViewService(self.db, self.generation, self.characters)
        session = multi.create_session(profile["character_id"])
        generated = asyncio.run(
            multi.generate_next(
                session["session_id"],
                {"provider_id": "mock", "positive_prompt": "blue hair"},
            )
        )
        prompt = generated["generation"]["metadata"]["positive_prompt"]
        self.assertIn("teal hair", prompt)
        self.assertNotIn("blue hair", prompt)

    def test_unknown_color_conflict_is_dropped(self) -> None:
        composed = PromptComposer().compose(
            {
                "identity_lock": {"hair_color": "teal hair"},
                "user_input": "blue hair, looking left",
            }
        )
        self.assertIn("teal hair", composed["positive_prompt"])
        self.assertNotIn("blue hair", composed["positive_prompt"])

    def test_schema_rejects_bad_warnings_and_empty_prompt(self) -> None:
        payload = _valid_payload()
        payload["warnings"] = [123]
        with self.assertRaises(PromptError):
            validate_prompt_payload(payload)
        payload = _valid_payload()
        payload["views"]["front"]["positive_prompt"] = "  "
        with self.assertRaises(PromptError):
            validate_prompt_payload(payload)

    def test_comfy_vae_node_does_not_collide(self) -> None:
        comfy = ComfyUIImageProvider("http://127.0.0.1:9", self.config.storage.generated)
        workflow = comfy.build_workflow(
            {
                "checkpoint": "demo.safetensors",
                "lora_stack": [{"name": "hero", "path": "hero.safetensors", "weight": 1}],
                "vae": "demo.vae.pt",
            }
        )
        self.assertEqual(workflow["11"]["class_type"], "VAELoader")
        self.assertNotIn("20", workflow)


class RetestArtifactTests(unittest.TestCase):
    """#10 Artifact / Export。"""

    def setUp(self) -> None:
        self.config = load_config(_ROOT)
        ensure_storage_dirs(self.config)
        self.db = Database(self.config.storage.runtime / f"retest10_{uuid4().hex}.sqlite3")
        self.characters = CharacterService(self.db, self.config)
        self.gpu = GpuResourceManager(allow_unknown=True)
        self.manager = ThreeDGenerationManager(
            self.config,
            self.db,
            self.gpu,
            self.characters,
        )

    def test_cross_format_reimport_uses_separate_dirs(self) -> None:
        profile = self.characters.create("Cross")
        glb = self.config.storage.generated / f"cross_{uuid4().hex}.glb"
        fbx = self.config.storage.generated / f"cross_{uuid4().hex}.fbx"
        write_cube_glb(glb)
        write_cube_fbx(fbx)
        blender = BlenderService(self.config, self.db, self.manager.artifacts)
        first = blender.reimport(str(glb), profile["character_id"], None)
        second = blender.reimport(str(fbx), profile["character_id"], None)
        self.assertIn("reimport", first["artifact"]["file_path"])
        self.assertIn("glb", first["artifact"]["file_path"])
        self.assertIn("fbx", second["artifact"]["file_path"])

    def test_failed_export_can_retry(self) -> None:
        exporter = MeshExporter(self.config)
        fake = self.config.storage.runtime / f"bad_{uuid4().hex}.fbx"
        fake.write_text("; hello\n", encoding="utf-8")
        out = self.config.storage.runtime / f"retry_{uuid4().hex[:8]}"
        with self.assertRaises(ThreeDError):
            exporter.export_package(fake, out, "fbx")
        self.assertFalse(out.exists())
        cube = self.config.storage.runtime / f"cube_{uuid4().hex}.fbx"
        write_cube_fbx(cube)
        manifest = exporter.export_package(cube, out, "fbx")
        self.assertTrue(Path(manifest["output"]).is_file())

    def test_gltf_external_refs_are_packed(self) -> None:
        src_dir = self.config.storage.runtime / f"gltf_{uuid4().hex[:8]}"
        src_dir.mkdir(parents=True, exist_ok=True)
        blob = src_dir / "mesh.bin"
        blob.write_bytes(b"\x00" * 96)
        gltf = src_dir / "mesh.gltf"
        gltf.write_text(
            json.dumps(
                {
                    "asset": {"version": "2.0"},
                    "buffers": [{"uri": "mesh.bin", "byteLength": 96}],
                    "bufferViews": [
                        {"buffer": 0, "byteOffset": 0, "byteLength": 96}
                    ],
                    "accessors": [
                        {
                            "bufferView": 0,
                            "componentType": 5126,
                            "count": 8,
                            "type": "VEC3",
                        }
                    ],
                    "meshes": [
                        {"primitives": [{"attributes": {"POSITION": 0}}]}
                    ],
                    "nodes": [{"mesh": 0}],
                }
            ),
            encoding="utf-8",
        )
        exporter = MeshExporter(self.config)
        out = self.config.storage.runtime / f"pack_{uuid4().hex[:8]}"
        manifest = exporter.export_package(gltf, out, "gltf")
        self.assertTrue((out / "mesh.bin").is_file())
        self.assertTrue(Path(manifest["output"]).is_file())

    def test_glb_without_bin_and_fbx_without_faces_fail(self) -> None:
        glb = self.config.storage.runtime / f"nobin_{uuid4().hex}.glb"
        glb.write_bytes(b"glTF" + b"\x00" * 20)
        with self.assertRaises(ThreeDError):
            inspect_mesh(glb)
        fbx = self.config.storage.runtime / f"noface_{uuid4().hex}.fbx"
        fbx.write_text(
            "FBXHeaderExtension:  {\n    FBXVersion: 7400\n}\n"
            "Vertices: *24 {\n a: 0,0,0\n}\n",
            encoding="utf-8",
        )
        stats = inspect_mesh(fbx)
        self.assertFalse(stats["has_mesh"])
        cube = self.config.storage.runtime / f"cube_{uuid4().hex}.fbx"
        cube_stats = write_cube_fbx(cube)
        self.assertEqual(cube_stats["face_count"], 6)

    def test_reimport_rejects_unverified_and_traversal(self) -> None:
        blender = BlenderService(self.config, self.db, self.manager.artifacts)
        fake = self.config.storage.generated / f"empty_{uuid4().hex}.fbx"
        fake.write_text(
            "FBXHeaderExtension:  {\n    FBXVersion: 7400\n}\n",
            encoding="utf-8",
        )
        with self.assertRaises(BlenderError):
            blender.reimport(str(fake), None, None)
        with self.assertRaises(StorageError):
            safe_storage_id("../escape", "character_id")
        exporter_error = None
        try:
            self.manager.export_artifact("missing", "../fbx")
        except Exception as exc:
            exporter_error = exc
        self.assertIsNotNone(exporter_error)


class RetestPathTests(unittest.TestCase):
    """#12 パスと認証。"""

    def setUp(self) -> None:
        self.config = load_config(_ROOT)
        ensure_storage_dirs(self.config)

    def test_denied_secret_names(self) -> None:
        for name in (".env.local", ".envrc", "id_rsa", "credentials.json"):
            target = self.config.storage.runtime / name
            target.write_text("x", encoding="utf-8")
            with self.assertRaises(StorageError):
                resolve_user_path(str(target), self.config)

    def test_scan_skips_escaping_symlink(self) -> None:
        outside = self.config.storage.runtime / f"outside_{uuid4().hex}.safetensors"
        outside.write_bytes(b"secret-model")
        link = self.config.storage.models / f"link_{uuid4().hex}.safetensors"
        try:
            os.symlink(outside, link)
        except OSError:
            self.skipTest("この環境ではシンボリックリンクを作れません。")
        found = scan_models([self.config.storage.models])
        paths = {item["file_path"] for item in found}
        self.assertNotIn(str(outside.resolve()), paths)
        if link.exists() or link.is_symlink():
            link.unlink()

    def test_docs_require_token(self) -> None:
        with patch.dict(os.environ, {"MODELFORGE_API_TOKEN": "test-token"}):
            client = TestClient(create_app())
            denied = client.get("/docs")
            self.assertEqual(denied.status_code, 401)
            allowed = client.get(
                "/docs",
                headers={"Authorization": "Bearer test-token"},
            )
            self.assertEqual(allowed.status_code, 200)

    def test_async_image_job_can_be_started(self) -> None:
        client = TestClient(create_app())
        started = client.post(
            "/api/image/jobs",
            json={"provider_id": "mock", "positive_prompt": "async"},
        )
        self.assertEqual(started.status_code, 200)
        job_id = started.json()["job_id"]
        status = started.json()["status"]
        for _ in range(40):
            current = client.get(f"/api/image/jobs/{job_id}")
            status = current.json()["status"]
            if status in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.1)
        self.assertEqual(status, "completed")
        cancelled = client.post(f"/api/image/jobs/{job_id}/cancel")
        self.assertEqual(cancelled.status_code, 200)


if __name__ == "__main__":
    unittest.main()
