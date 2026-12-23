"""再テスト第6回の残件。実モデル・実GPU・実Blenderは使わない。"""

from __future__ import annotations

import asyncio
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from modelforge.api.app import create_app
from modelforge.character.service import CharacterService
from modelforge.config import load_config
from modelforge.db.store import Database
from modelforge.env_settings import public_env_status, save_env_settings
from modelforge.errors import ProviderError, PromptError, ThreeDError
from modelforge.gpu.manager import GpuResourceManager
from modelforge.image.generation import GenerationManager
from modelforge.lora.service import LoraService
from modelforge.prompt.composer import PromptComposer
from modelforge.prompt.schema import validate_prompt_payload
from modelforge.storage import ensure_storage_dirs
from modelforge.threed.export import MeshExporter
from modelforge.threed.meshutil import inspect_mesh
from tests.fakes import FakeImageProvider
from tests.samples import write_cube_fbx, write_cube_glb

_ROOT = Path(__file__).resolve().parents[1]


def _sheet_payload() -> dict:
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


def _rewrite_glb(path: Path, mutator) -> None:
    """既存 GLB の JSON だけを書き換える。"""
    data = path.read_bytes()
    chunk_len = struct.unpack_from("<I", data, 12)[0]
    payload = json.loads(data[20:20 + chunk_len].decode("utf-8"))
    mutator(payload)
    json_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * json_pad
    rest = data[20 + chunk_len:]
    total = 12 + 8 + len(json_bytes) + len(rest)
    header = struct.pack("<III", 0x46546C67, 2, total)
    json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    path.write_bytes(header + json_chunk + rest)


class SixthEnvSecurityTests(unittest.TestCase):
    """#16 無認証 env 変更、トークン、URL マスク。"""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.env_path = Path(self.temp.name) / ".env"
        self.env_patch = patch.dict(
            os.environ,
            {"MODELFORGE_ENV_FILE": str(self.env_path)},
            clear=False,
        )
        self.env_patch.start()
        self._previous_token = os.environ.get("MODELFORGE_API_TOKEN")
        self._previous_hf = os.environ.get("HF_TOKEN")
        os.environ.pop("MODELFORGE_API_TOKEN", None)
        os.environ.pop("HF_TOKEN", None)
        self.client = TestClient(create_app())
        index = self.client.get("/")
        self.csrf = index.text.split(
            'name="modelforge-env-csrf" content="',
            1,
        )[1].split('"', 1)[0]

    def tearDown(self) -> None:
        if self._previous_token is None:
            os.environ.pop("MODELFORGE_API_TOKEN", None)
        else:
            os.environ["MODELFORGE_API_TOKEN"] = self._previous_token
        if self._previous_hf is None:
            os.environ.pop("HF_TOKEN", None)
        else:
            os.environ["HF_TOKEN"] = self._previous_hf
        for key in (
            "MODELFORGE_BLENDER_PATH",
            "MODELFORGE_FORGE_URL",
            "MODELFORGE_LORA_TRAINER",
        ):
            os.environ.pop(key, None)
        self.env_patch.stop()
        self.temp.cleanup()

    def test_unauthenticated_put_cannot_change_executable_or_clear_token(self) -> None:
        blender = Path(self.temp.name) / "blender.exe"
        blender.write_bytes(b"fake")
        denied = self.client.put(
            "/api/env",
            json={"values": {"MODELFORGE_BLENDER_PATH": str(blender.resolve())}},
        )
        self.assertEqual(denied.status_code, 401)
        self.assertNotIn("MODELFORGE_BLENDER_PATH", os.environ)
        trainer = self.client.put(
            "/api/env",
            json={"values": {"MODELFORGE_LORA_TRAINER": str(Path("/bin/sh"))}},
        )
        self.assertEqual(trainer.status_code, 401)
        headers = {"X-ModelForge-Env-Csrf": self.csrf}
        saved = self.client.put(
            "/api/env",
            json={"values": {"MODELFORGE_API_TOKEN": "live-token"}},
            headers=headers,
        )
        self.assertEqual(saved.status_code, 200)
        # 保存直後から認証が必要になる。
        locked = self.client.get("/api/env")
        self.assertEqual(locked.status_code, 401)
        cleared = self.client.put(
            "/api/env",
            json={"clear": ["MODELFORGE_API_TOKEN"]},
        )
        self.assertEqual(cleared.status_code, 401)
        self.assertEqual(os.environ.get("MODELFORGE_API_TOKEN"), "live-token")
        allowed = self.client.put(
            "/api/env",
            json={"clear": ["MODELFORGE_API_TOKEN"]},
            headers={"X-ModelForge-Token": "live-token"},
        )
        self.assertEqual(allowed.status_code, 200)
        self.assertFalse(os.environ.get("MODELFORGE_API_TOKEN"))

    def test_csrf_rejects_unsafe_executable_paths(self) -> None:
        headers = {"X-ModelForge-Env-Csrf": self.csrf}
        evil = Path(self.temp.name) / "evil.sh"
        evil.write_text("echo pwn\n", encoding="utf-8")
        blender = self.client.put(
            "/api/env",
            json={"values": {"MODELFORGE_BLENDER_PATH": str(evil.resolve())}},
            headers=headers,
        )
        self.assertEqual(blender.status_code, 400)
        cmd = Path(self.temp.name) / "cmd.exe"
        cmd.write_bytes(b"fake")
        named = self.client.put(
            "/api/env",
            json={"values": {"MODELFORGE_BLENDER_PATH": str(cmd.resolve())}},
            headers=headers,
        )
        self.assertEqual(named.status_code, 400)
        real = Path(self.temp.name) / "blender.exe"
        real.write_bytes(b"fake")
        accepted = self.client.put(
            "/api/env",
            json={"values": {"MODELFORGE_BLENDER_PATH": str(real.resolve())}},
            headers=headers,
        )
        self.assertEqual(accepted.status_code, 200)

    def test_url_credentials_are_masked_and_env_is_private(self) -> None:
        headers = {"X-ModelForge-Env-Csrf": self.csrf}
        saved = self.client.put(
            "/api/env",
            json={
                "values": {
                    "MODELFORGE_FORGE_URL": "http://alice:secret@127.0.0.1:7860",
                }
            },
            headers=headers,
        )
        self.assertEqual(saved.status_code, 200)
        self.assertNotIn("alice:secret", saved.text)
        self.assertNotIn(":secret@", saved.text)
        field = next(
            item
            for item in saved.json()["fields"]
            if item["key"] == "MODELFORGE_FORGE_URL"
        )
        self.assertEqual(field["value"], "http://alice:***@127.0.0.1:7860")
        host = self.client.get("/api/env", headers={"Host": "evil.example"})
        self.assertEqual(host.status_code, 400)
        if os.name != "nt":
            mode = self.env_path.stat().st_mode & 0o777
            self.assertEqual(mode, 0o600)

    def test_save_does_not_use_fixed_env_tmp_name(self) -> None:
        leftover = Path(self.temp.name) / ".env.tmp"
        leftover.write_text("do-not-touch\n", encoding="utf-8")
        config = load_config(_ROOT)
        save_env_settings(config, {"HF_TOKEN": "tmp-token"})
        # 固定名 .env.tmp は使わず、既存ファイルを上書きしない。
        self.assertEqual(leftover.read_text(encoding="utf-8"), "do-not-touch\n")
        self.assertTrue(self.env_path.is_file())

    def test_env_tmp_symlink_does_not_overwrite_target(self) -> None:
        victim = Path(self.temp.name) / "victim.txt"
        victim.write_text("keep-me\n", encoding="utf-8")
        trap = Path(self.temp.name) / ".env.tmp"
        try:
            trap.symlink_to(victim)
        except OSError:
            self.skipTest("シンボリックリンクを作れない環境")
        config = load_config(_ROOT)
        save_env_settings(config, {"HF_TOKEN": "symlink-token"})
        self.assertEqual(victim.read_text(encoding="utf-8"), "keep-me\n")
        self.assertIn("HF_TOKEN=symlink-token", self.env_path.read_text(encoding="utf-8"))
        status = public_env_status(config)
        self.assertTrue(status["hf_token_set"])


class SixthStartBatTests(unittest.TestCase):
    """#15 start.bat の遅延展開。"""

    def test_backup_exist_check_uses_delayed_expansion(self) -> None:
        raw = (_ROOT / "start.bat").read_bytes()
        text = raw.decode("utf-8")
        self.assertIn(b'if not exist "!BACKUP_DIR!" (', raw)
        self.assertNotIn(b'if not exist "!BACKUP_DIR%" (', raw)
        # 実ファイルの該当行を取り出し、閉じ記号が ! であることを確認する。
        line = next(
            item.strip()
            for item in text.splitlines()
            if item.strip().startswith("if not exist") and "BACKUP_DIR" in item
        )
        self.assertEqual(line, 'if not exist "!BACKUP_DIR!" (')
        if os.name != "nt":
            return
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / ".venv").mkdir()
            script = work / "from_start_bat.bat"
            script.write_text(
                "\n".join(
                    [
                        "@echo off",
                        "setlocal EnableDelayedExpansion",
                        'set "BACKUP_DIR=.venv.backup-from-start"',
                        'ren ".venv" "!BACKUP_DIR!"',
                        line.replace(" (", " exit /b 3"),
                        "exit /b 0",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            completed = subprocess.run(
                ["cmd", "/c", str(script)],
                cwd=str(work),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            self.assertTrue((work / ".venv.backup-from-start").is_dir())


class SixthSetsidTests(unittest.TestCase):
    """#7 setsid 子が即死しないこと。"""

    def test_setsid_child_stays_alive_after_session_split(self) -> None:
        marker = _ROOT / "runtime" / f"sixth_setsid_{uuid4().hex}.pid"
        marker.parent.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            child_code = (
                "import time\n"
                f"open(r'{marker}', 'w', encoding='utf-8').write(str(__import__('os').getpid()))\n"
                "time.sleep(5)\n"
            )
        else:
            child_code = (
                "import os, time\n"
                "os.setsid()\n"
                f"open(r'{marker}', 'w', encoding='utf-8').write(str(os.getpid()))\n"
                "time.sleep(5)\n"
            )
        process = subprocess.Popen(
            [sys.executable, "-c", child_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            child_pid = 0
            for _ in range(50):
                if marker.is_file() and marker.read_text(encoding="utf-8").strip():
                    child_pid = int(marker.read_text(encoding="utf-8").strip())
                    break
                time.sleep(0.05)
            self.assertGreater(child_pid, 0)
            self.assertIsNone(process.poll())
            err = ""
            if process.stderr and process.poll() is not None:
                err = process.stderr.read()
            self.assertNotIn("PermissionError", err)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
            if process.stdout:
                process.stdout.close()
            if process.stderr:
                process.stderr.close()
            if marker.exists():
                marker.unlink()


class SixthPromptAndImageTests(unittest.TestCase):
    """#9 矛盾除去、img2img、検証、result_id。"""

    def setUp(self) -> None:
        self.config = load_config(_ROOT)
        ensure_storage_dirs(self.config)
        self.db = Database(self.config.storage.runtime / f"sixth_{uuid4().hex}.sqlite3")
        self.generation = GenerationManager(
            self.config,
            self.db,
            GpuResourceManager(allow_unknown=True),
            CharacterService(self.db, self.config),
            LoraService(self.db, self.config),
        )

    def test_conflict_removal_covers_remaining_lock_fields(self) -> None:
        composer = PromptComposer()
        hair = composer.compose(
            {
                "identity_lock": {"hair_color": "red hair", "eye_color": "green eyes"},
                "user_input": "azure hair, 青い髪, azure eyes, looking left",
            }
        )
        self.assertNotIn("azure hair", hair["positive_prompt"])
        self.assertNotIn("青い髪", hair["positive_prompt"])
        self.assertNotIn("azure eyes", hair["positive_prompt"])
        outfit = composer.compose(
            {
                "identity_lock": {
                    "outfit": "black coat",
                    "hairstyle": "long hair",
                    "body": "slim",
                    "accessories": ["glasses"],
                },
                "user_input": (
                    "blue dress, short hair, muscular body, hat accessory, looking left"
                ),
            }
        )
        self.assertNotIn("blue dress", outfit["positive_prompt"])
        self.assertNotIn("short hair", outfit["positive_prompt"])
        self.assertNotIn("muscular body", outfit["positive_prompt"])
        self.assertNotIn("hat accessory", outfit["positive_prompt"])
        negative = composer.compose(
            {
                "identity_lock": {"hair_color": "red hair"},
                "user_input": "portrait",
                "fixed_negative": "red hair, extra fingers",
            }
        )
        self.assertNotIn("red hair", negative["negative_prompt"])
        self.assertIn("extra fingers", negative["negative_prompt"])

    def test_schema_rejects_typed_lists_and_blank_payload(self) -> None:
        payload = _sheet_payload()
        payload["character_identity"]["accessories"] = [123]
        with self.assertRaises(PromptError):
            validate_prompt_payload(payload)
        payload = _sheet_payload()
        payload["global_generation_settings"]["consistency_rules"] = [123]
        with self.assertRaises(PromptError):
            validate_prompt_payload(payload)
        payload = _sheet_payload()
        for key, value in list(payload["character_identity"].items()):
            if isinstance(value, str):
                payload["character_identity"][key] = ""
        for key, value in list(payload["global_generation_settings"].items()):
            if isinstance(value, str):
                payload["global_generation_settings"][key] = ""
        with self.assertRaises(PromptError):
            validate_prompt_payload(payload)
        validate_prompt_payload(_sheet_payload())

    def test_img2img_is_rejected_and_capability_is_honest(self) -> None:
        caps = asyncio.run(FakeImageProvider(self.config.storage.generated).get_capabilities())
        self.assertFalse(caps["img2img"])
        with self.assertRaises(ProviderError):
            asyncio.run(
                self.generation.generate_now(
                    {
                        "provider_id": "fake",
                        "positive_prompt": "hero",
                        "init_image": "missing.png",
                        "denoise": 0.4,
                    }
                )
            )
        client = TestClient(create_app())
        denied = client.post(
            "/api/image/generate",
            json={
                "provider_id": "fake",
                "positive_prompt": "hero",
                "init_image": "missing.png",
            },
        )
        self.assertEqual(denied.status_code, 400)

    def test_submitted_result_has_no_result_id(self) -> None:
        async def fake_generate(self, request):
            return {
                "job_id": request.get("job_id"),
                "status": "submitted",
                "progress": 0.1,
                "provider_id": "fake",
            }

        with patch.object(FakeImageProvider, "generate", fake_generate):
            result = asyncio.run(
                self.generation.generate_now(
                    {"provider_id": "fake", "positive_prompt": "hero"}
                )
            )
        self.assertEqual(result["status"], "submitted")
        self.assertNotIn("result_id", result)
        rows = self.db.query("SELECT result_id FROM generation_results")
        self.assertEqual(rows, [])


class SixthMeshExportTests(unittest.TestCase):
    """#10 実体突合せ、URI 制限、blend 明示。"""

    def setUp(self) -> None:
        self.config = load_config(_ROOT)
        ensure_storage_dirs(self.config)

    def test_declared_mesh_sizes_must_match_payload(self) -> None:
        glb = self.config.storage.runtime / f"mismatch_{uuid4().hex}.glb"
        write_cube_glb(glb)
        def _lie_about_buffer(payload: dict) -> None:
            # 宣言 buffer を小さくし、bufferView だけ大きく見せる。
            payload["buffers"][0]["byteLength"] = 4
            payload["bufferViews"][0]["byteLength"] = 168

        _rewrite_glb(glb, _lie_about_buffer)
        stats = inspect_mesh(glb)
        self.assertFalse(stats["has_mesh"])
        exporter = MeshExporter(self.config)
        with self.assertRaises(ThreeDError):
            exporter.export_package(
                glb,
                self.config.storage.runtime / f"out_mismatch_{uuid4().hex[:8]}",
                "glb",
            )
        count_glb = self.config.storage.runtime / f"count_{uuid4().hex}.glb"
        write_cube_glb(count_glb)
        _rewrite_glb(
            count_glb,
            lambda payload: payload["accessors"][0].__setitem__("count", 100000),
        )
        self.assertFalse(inspect_mesh(count_glb)["has_mesh"])
        index_glb = self.config.storage.runtime / f"index_{uuid4().hex}.glb"
        write_cube_glb(index_glb)
        _rewrite_glb(
            index_glb,
            lambda payload: payload["meshes"][0]["primitives"][0]["attributes"].__setitem__(
                "POSITION",
                99,
            ),
        )
        self.assertFalse(inspect_mesh(index_glb)["has_mesh"])
        fbx = self.config.storage.runtime / f"fbx_{uuid4().hex}.fbx"
        write_cube_fbx(fbx)
        text = fbx.read_text(encoding="utf-8").replace("Vertices: *24", "Vertices: *24")
        text = text.replace(
            "a: -50,-50,-50,50,-50,-50,50,50,-50,-50,50,-50,-50,-50,50,50,-50,50,50,50,50,-50,50,50",
            "a: 0,0,0",
        )
        fbx.write_text(text, encoding="utf-8")
        self.assertFalse(inspect_mesh(fbx)["has_mesh"])

    def test_gltf_absolute_and_parent_uris_are_rejected(self) -> None:
        secret = self.config.storage.runtime / f"secret_{uuid4().hex}.bin"
        secret.write_bytes(b"TOPSECRET" + b"\x00" * 90)
        src_dir = self.config.storage.runtime / f"gltf_abs_{uuid4().hex[:8]}"
        src_dir.mkdir(parents=True, exist_ok=True)
        gltf = src_dir / "mesh.gltf"
        gltf.write_text(
            json.dumps(
                {
                    "asset": {"version": "2.0"},
                    "buffers": [{"uri": str(secret.resolve()), "byteLength": 96}],
                    "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 96}],
                    "accessors": [
                        {
                            "bufferView": 0,
                            "componentType": 5126,
                            "count": 8,
                            "type": "VEC3",
                        }
                    ],
                    "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
                }
            ),
            encoding="utf-8",
        )
        self.assertFalse(inspect_mesh(gltf)["has_mesh"])
        exporter = MeshExporter(self.config)
        out = self.config.storage.runtime / f"abs_out_{uuid4().hex[:8]}"
        with self.assertRaises(ThreeDError):
            exporter.export_package(gltf, out, "gltf")
        self.assertFalse(out.exists())
        parent = src_dir / "dotdot.gltf"
        parent.write_text(
            json.dumps(
                {
                    "asset": {"version": "2.0"},
                    "buffers": [{"uri": "../" + secret.name, "byteLength": 96}],
                    "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 96}],
                    "accessors": [
                        {
                            "bufferView": 0,
                            "componentType": 5126,
                            "count": 8,
                            "type": "VEC3",
                        }
                    ],
                    "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
                }
            ),
            encoding="utf-8",
        )
        self.assertFalse(inspect_mesh(parent)["has_mesh"])

    def test_valid_blend_is_documented_as_always_rejected_without_blender(self) -> None:
        index = (_ROOT / "modelforge" / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIn("正常な .blend も含めて", index)
        guide = (_ROOT / "docs" / "UI_GUIDE.md").read_text(encoding="utf-8")
        self.assertIn("正常な `.blend` も常時拒否", guide)
        blend = self.config.storage.runtime / f"validish_{uuid4().hex}.blend"
        blend.write_bytes(b"BLENDER-v300" + b"\x00" * 64)
        self.assertFalse(inspect_mesh(blend)["has_mesh"])


if __name__ == "__main__":
    unittest.main()
