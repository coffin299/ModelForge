"""GitHub Issue #1〜#6 の回帰テスト。実モデルは使わない。"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from modelforge.api.app import create_app
from modelforge.blender.service import BlenderService
from modelforge.character.service import CharacterService
from modelforge.cli import main as cli_main
from modelforge.config import load_config, remap_destination
from modelforge.db.store import Database
from modelforge.errors import (
    ConfigError,
    GpuError,
    JobError,
    PromptError,
    ProviderError,
    StorageError,
    ThreeDError,
)
from modelforge.gpu.manager import GpuResourceManager
from modelforge.gpu.residency import ModelResidencyController
from modelforge.image.generation import GenerationManager
from modelforge.image.pngutil import write_solid_png
from modelforge.image.providers.comfyui import ComfyUIImageProvider
from modelforge.image.providers.forge import ForgeImageProvider
from modelforge.lora.service import LoraService
from modelforge.multiview.service import MultiViewService
from modelforge.prompt.composer import PromptComposer
from modelforge.storage import ensure_storage_dirs, resolve_scan_path, resolve_user_path
from modelforge.threed.export import MeshExporter
from modelforge.threed.generation import ThreeDGenerationManager
from modelforge.threed.inputs import ThreeDInputProcessor
from modelforge.threed.meshutil import inspect_mesh, write_cube_glb

_ROOT = Path(__file__).resolve().parents[1]


def _load_safety():
    """scripts/check_repo_safety.py をモジュールとして読む。"""
    path = _ROOT / "scripts" / "check_repo_safety.py"
    spec = importlib.util.spec_from_file_location("check_repo_safety", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _distinct_views(root: Path, prefix: str) -> dict[str, str]:
    """方向ごとに別色の PNG を作る。"""
    colors = {
        "front": (210, 20, 20),
        "left": (20, 210, 20),
        "right": (20, 20, 210),
        "back": (210, 210, 20),
    }
    views = {}
    for name, color in colors.items():
        path = root / f"{prefix}_{name}.png"
        write_solid_png(path, 64, 64, color)
        views[name] = str(path)
    return views


class _FailUnload:
    """Eject 失敗を再現する Provider。"""

    def __init__(self) -> None:
        self.loaded = True

    async def unload_model(self) -> dict:
        return {"ejected": False, "warning": "unload failed"}


class Issue1GpuTests(unittest.TestCase):
    """GPU 排他、Eject 失敗停止、キャンセル。"""

    def test_eject_failure_halts_scheduler(self) -> None:
        gpu = GpuResourceManager(allow_unknown=True)
        residency = ModelResidencyController(gpu, eject_after_use=True, settle_ms=0)
        broken = _FailUnload()
        residency.remember("llm", broken)
        with self.assertRaises(GpuError):
            asyncio.run(residency.prepare("image"))
        self.assertIn("llm", residency.loaded_roles())
        self.assertTrue(residency.status()["halted"])
        with self.assertRaises(GpuError):
            asyncio.run(residency.prepare("image"))

    def test_owner_token_and_double_acquire(self) -> None:
        gpu = GpuResourceManager(mode="shared", allow_unknown=True)
        token = gpu.acquire("image")
        with self.assertRaises(GpuError):
            gpu.acquire("llm")
        with self.assertRaises(GpuError):
            gpu.acquire("image")
        with self.assertRaises(GpuError):
            gpu.release("image", "wrong-token")
        self.assertEqual(gpu.active_role, "image")
        gpu.release("image", token)
        self.assertIsNone(gpu.active_role)

    def test_eject_after_use_override_is_not_persisted(self) -> None:
        gpu = GpuResourceManager(allow_unknown=True)
        residency = ModelResidencyController(gpu, eject_after_use=True, settle_ms=0)
        asyncio.run(residency.prepare("image", eject_after_use=False))
        asyncio.run(residency.finish("image", owner_token=residency._owner_token))
        self.assertTrue(residency.eject_after_use)

    def test_unimplemented_unload_is_not_success(self) -> None:
        gpu = GpuResourceManager(allow_unknown=True)
        residency = ModelResidencyController(gpu, eject_after_use=True, settle_ms=0)

        class Bare:
            pass

        with self.assertRaises(GpuError):
            asyncio.run(residency.finish("image", Bare()))


class Issue2ApprovalTests(unittest.TestCase):
    """承認ゲートと 3D 入力。"""

    def setUp(self) -> None:
        self.config = load_config(_ROOT)
        ensure_storage_dirs(self.config)
        self.db = Database(self.config.storage.runtime / f"issue2_{uuid4().hex}.sqlite3")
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
        self.threed = ThreeDGenerationManager(
            self.config,
            self.db,
            self.gpu,
            self.characters,
        )

    def test_unapproved_front_blocks_next_view(self) -> None:
        profile = self.characters.create("Gate")
        multi = MultiViewService(self.db, self.generation, self.characters)
        session = multi.create_session(profile["character_id"])
        asyncio.run(
            multi.generate_next(
                session["session_id"],
                {"provider_id": "mock", "positive_prompt": "hero"},
            )
        )
        with self.assertRaises(JobError):
            asyncio.run(
                multi.generate_next(
                    session["session_id"],
                    {"provider_id": "mock", "positive_prompt": "hero"},
                )
            )

    def test_unapproved_reference_is_not_3d_input(self) -> None:
        profile = self.characters.create("Refs")
        image = self.config.storage.generated / f"unapproved_{uuid4().hex}.png"
        write_solid_png(image, 64, 64, (10, 20, 30))
        self.characters.add_reference(
            profile["character_id"],
            str(image),
            view_id="front",
            approved=False,
        )
        processor = ThreeDInputProcessor(self.config, self.characters)
        prepared = processor.extract_from_character(profile["character_id"], "job_gate")
        self.assertNotIn("front", prepared.get("views") or {})
        self.assertIn("front", prepared["missing"])

    def test_duplicate_and_broken_views_fail_before_provider(self) -> None:
        same = self.config.storage.generated / f"same_{uuid4().hex}.png"
        write_solid_png(same, 64, 64)
        with self.assertRaises(ThreeDError):
            asyncio.run(
                self.threed.generate_now(
                    {
                        "provider_id": "mock",
                        "views": {
                            "front": str(same),
                            "left": str(same),
                            "right": str(same),
                            "back": str(same),
                        },
                    }
                )
            )
        broken = self.config.storage.generated / f"broken_{uuid4().hex}.png"
        broken.write_bytes(b"not-a-png")
        views = _distinct_views(self.config.storage.generated, f"ok_{uuid4().hex}")
        views["back"] = str(broken)
        with self.assertRaises(Exception):
            asyncio.run(
                self.threed.generate_now({"provider_id": "mock", "views": views})
            )


class Issue3PromptTests(unittest.TestCase):
    """Identity Lock、LLM 検証、LoRA / VAE。"""

    def setUp(self) -> None:
        self.config = load_config(_ROOT)
        ensure_storage_dirs(self.config)
        self.db = Database(self.config.storage.runtime / f"issue3_{uuid4().hex}.sqlite3")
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

    def test_lock_wins_over_positive_prompt(self) -> None:
        profile = self.characters.create("Lock")
        self.characters.set_locks(profile["character_id"], {"hair_color": "red hair"})
        result = asyncio.run(
            self.generation.generate_now(
                {
                    "provider_id": "mock",
                    "character_id": profile["character_id"],
                    "positive_prompt": "blue hair only",
                }
            )
        )
        prompt = result["metadata"]["positive_prompt"]
        self.assertIn("red hair", prompt)
        self.assertNotIn("blue hair", prompt)

    def test_invalid_llm_payload_and_missing_character(self) -> None:
        with self.assertRaises(PromptError):
            asyncio.run(
                self.generation.generate_now(
                    {
                        "provider_id": "mock",
                        "llm_payload": {"broken": True},
                    }
                )
            )
        with self.assertRaises(StorageError):
            asyncio.run(
                self.generation.generate_now(
                    {
                        "provider_id": "mock",
                        "character_id": "missing-character",
                    }
                )
            )

    def test_composer_drops_conflicting_hair(self) -> None:
        composed = PromptComposer().compose(
            {
                "identity_lock": {"hair_color": "red hair"},
                "user_input": "blue hair, looking left",
            }
        )
        self.assertIn("red hair", composed["positive_prompt"])
        self.assertIn("looking left", composed["positive_prompt"])
        self.assertNotIn("blue hair", composed["positive_prompt"])

    def test_forge_and_comfy_apply_lora_and_reject_refs(self) -> None:
        forge = ForgeImageProvider("http://127.0.0.1:9", self.config.storage.generated)
        comfy = ComfyUIImageProvider("http://127.0.0.1:9", self.config.storage.generated)
        forge_caps = asyncio.run(forge.get_capabilities())
        comfy_caps = asyncio.run(comfy.get_capabilities())
        self.assertTrue(forge_caps["lora"])
        self.assertTrue(forge_caps["vae"])
        self.assertFalse(forge_caps["reference_images"])
        self.assertFalse(comfy_caps["reference_images"])
        workflow = comfy.build_workflow(
            {
                "checkpoint": "demo.safetensors",
                "positive_prompt": "hero",
                "lora_stack": [
                    {"name": "hero", "path": "hero.safetensors", "weight": 0.8}
                ],
                "vae": "demo.vae.pt",
            }
        )
        self.assertEqual(workflow["10"]["class_type"], "LoraLoader")
        self.assertEqual(workflow["11"]["class_type"], "VAELoader")
        self.assertFalse(forge_caps["img2img"])
        self.assertFalse(comfy_caps["img2img"])
        with self.assertRaises(ProviderError):
            asyncio.run(
                forge.generate(
                    {
                        "job_id": "x",
                        "positive_prompt": "hero",
                        "reference_images": ["a.png"],
                    }
                )
            )


class Issue4ArtifactTests(unittest.TestCase):
    """原本保護と Export 検証。"""

    def setUp(self) -> None:
        self.config = load_config(_ROOT)
        ensure_storage_dirs(self.config)
        self.db = Database(self.config.storage.runtime / f"issue4_{uuid4().hex}.sqlite3")
        self.characters = CharacterService(self.db, self.config)
        self.gpu = GpuResourceManager(allow_unknown=True)
        self.manager = ThreeDGenerationManager(
            self.config,
            self.db,
            self.gpu,
            self.characters,
        )

    def test_version_uses_max_and_does_not_overwrite(self) -> None:
        profile = self.characters.create("Ver")
        views = _distinct_views(self.config.storage.generated, f"ver_{uuid4().hex}")
        for view_id, path in views.items():
            self.characters.add_reference(
                profile["character_id"],
                path,
                view_id=view_id,
                approved=True,
            )
        root = (
            self.config.storage.characters
            / profile["character_id"]
            / "3d"
            / "generated"
        )
        (root / "v001").mkdir(parents=True, exist_ok=True)
        (root / "v003").mkdir(parents=True, exist_ok=True)
        marker = root / "v003" / "original_mesh.glb"
        marker.write_bytes(b"keep-me")
        job = asyncio.run(
            self.manager.generate_now(
                {
                    "provider_id": "mock",
                    "character_id": profile["character_id"],
                    "views": views,
                }
            )
        )
        self.assertEqual(job["status"], "completed")
        self.assertTrue((root / "v004").is_dir())
        self.assertEqual(marker.read_bytes(), b"keep-me")

    def test_reimport_copies_and_rejects_missing_parent(self) -> None:
        source = self.config.storage.generated / f"re_{uuid4().hex}.glb"
        write_cube_glb(source)
        profile = self.characters.create("Reimport")
        blender = BlenderService(self.config, self.db, self.manager.artifacts)
        first = blender.reimport(str(source), profile["character_id"], None)
        second = blender.reimport(str(source), profile["character_id"], None)
        self.assertNotEqual(
            first["artifact"]["file_path"],
            second["artifact"]["file_path"],
        )
        self.assertNotEqual(first["artifact"]["file_path"], str(source.resolve()))
        with self.assertRaises(ThreeDError):
            blender.reimport(str(source), None, "missing-parent")

    def test_export_validation_rejects_fake_meshes(self) -> None:
        exporter = MeshExporter(self.config)
        fake_fbx = self.config.storage.runtime / f"hello_{uuid4().hex}.fbx"
        fake_fbx.write_text("; hello\n", encoding="utf-8")
        with self.assertRaises(ThreeDError):
            exporter.export_package(
                fake_fbx,
                self.config.storage.runtime / f"out_fbx_{uuid4().hex[:8]}",
                "fbx",
            )
        header = self.config.storage.runtime / f"header_{uuid4().hex}.fbx"
        header.write_text(
            "FBXHeaderExtension:  {\n    FBXVersion: 7400\n}\n",
            encoding="utf-8",
        )
        with self.assertRaises(ThreeDError):
            exporter.export_package(
                header,
                self.config.storage.runtime / f"out_header_{uuid4().hex[:8]}",
                "fbx",
            )
        blend = self.config.storage.runtime / f"tiny_{uuid4().hex}.blend"
        blend.write_bytes(b"BLENDER-v300")
        stats = inspect_mesh(blend)
        self.assertFalse(stats["has_mesh"])
        gltf = self.config.storage.runtime / f"missing_{uuid4().hex}.gltf"
        gltf.write_text(
            '{"asset":{"version":"2.0"},"buffers":[{"uri":"missing.bin","byteLength":4}],'
            '"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],'
            '"accessors":[{"count":3,"type":"VEC3","componentType":5126}]}',
            encoding="utf-8",
        )
        gltf_stats = inspect_mesh(gltf)
        self.assertFalse(gltf_stats["has_mesh"])


class Issue5SafetyTests(unittest.TestCase):
    """リポジトリ安全検査。"""

    def test_current_repo_passes(self) -> None:
        module = _load_safety()
        self.assertEqual(module.main(), 0)

    def test_fake_repo_detects_misses_and_allows_identifiers(self) -> None:
        module = _load_safety()
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / ".gitignore").write_text("/hf_cache/\n", encoding="utf-8")
            (root / "auth.py").write_text("def get_hf_token():\n    return None\n", encoding="utf-8")
            (root / "hf.py").write_text("hf_hub_download()\n", encoding="utf-8")
            (root / ".env.local").write_text("SECRET=1\n", encoding="utf-8")
            (root / "KEY.PEM").write_text("not-a-real-key\n", encoding="utf-8")
            (root / "big.glb").write_bytes(b"x" * 2_000_000)
            (root / "weights.h5").write_bytes(b"y" * 2_000_000)
            token_a = "hf_" + ("a" * 24)
            token_b = "hf_" + ("b" * 24)
            (root / "leak.txt").write_text(f"{token_a}\n{token_b}\n", encoding="utf-8")
            files = [
                ".gitignore",
                "auth.py",
                "hf.py",
                ".env.local",
                "KEY.PEM",
                "big.glb",
                "weights.h5",
                "leak.txt",
            ]
            problems = module.inspect_files(root, files)
            joined = "\n".join(problems)
            self.assertNotIn(".gitignore", joined)
            self.assertNotIn("auth.py", joined)
            self.assertNotIn("hf.py", joined)
            self.assertIn(".env.local", joined)
            self.assertIn("KEY.PEM", joined)
            self.assertIn("big.glb", joined)
            self.assertIn("weights.h5", joined)
            self.assertIn("leak.txt", joined)


class Issue6PathAuthTests(unittest.TestCase):
    """パス検証と API 認証。"""

    def setUp(self) -> None:
        self.config = load_config(_ROOT)
        ensure_storage_dirs(self.config)

    def test_scan_and_user_path_are_confined(self) -> None:
        with self.assertRaises(StorageError):
            resolve_scan_path(str(_ROOT), self.config)
        with self.assertRaises(StorageError):
            resolve_user_path(str(_ROOT / ".env"), self.config)
        with self.assertRaises(StorageError):
            resolve_user_path(str(_ROOT / ".git" / "config"), self.config)
        allowed = resolve_scan_path(str(self.config.storage.models), self.config)
        self.assertEqual(allowed, self.config.storage.models.resolve())

    def test_remap_blocks_escape(self) -> None:
        with self.assertRaises(ConfigError):
            remap_destination("models/../../outside.bin", self.config)

    def test_scan_api_rejects_arbitrary_directory(self) -> None:
        client = TestClient(create_app())
        response = client.post(
            "/api/image/models/scan",
            json={"directories": [str(_ROOT)]},
        )
        self.assertEqual(response.status_code, 400)

    def test_non_loopback_requires_token(self) -> None:
        with patch.dict(os.environ, {"MODELFORGE_API_TOKEN": ""}):
            code = cli_main(["serve", "--host", "0.0.0.0", "--port", "8765"])
        self.assertEqual(code, 1)

    def test_api_token_middleware(self) -> None:
        with patch.dict(os.environ, {"MODELFORGE_API_TOKEN": "test-token"}):
            client = TestClient(create_app())
            denied = client.get("/api/image/providers")
            self.assertEqual(denied.status_code, 401)
            allowed = client.get(
                "/api/image/providers",
                headers={"Authorization": "Bearer test-token"},
            )
            self.assertEqual(allowed.status_code, 200)


if __name__ == "__main__":
    unittest.main()
