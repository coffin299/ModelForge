"""画像生成システムのテスト。実モデルは使わない。"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from modelforge.api.app import create_app
from modelforge.character.service import CharacterService
from modelforge.config import load_config
from modelforge.db.store import Database
from modelforge.errors import PromptError, ProviderError
from modelforge.gpu.manager import GpuResourceManager
from modelforge.image.generation import GenerationManager
from modelforge.lora.service import LoraService
from modelforge.multiview.service import MultiViewService
from modelforge.prompt.composer import PromptComposer
from modelforge.prompt.enhancer import PromptEnhancer
from modelforge.prompt.schema import validate_prompt_payload
from modelforge.prompt.system_prompt import SystemPromptManager
from modelforge.storage import ensure_storage_dirs
from modelforge.ui_prefs import load_ui_prefs, save_ui_prefs
from modelforge.training.dataset import DatasetBuilder
from modelforge.training.manager import TrainingManager
from tests.fakes import FakeImageProvider, FakePromptProvider, fake_llm
from tests.samples import write_solid_png, write_trainer_script

_ROOT = Path(__file__).resolve().parents[1]


def _sheet_payload(label: str, negative: str = "low quality") -> dict:
    """テスト用の Character Sheet Planner JSON を作る。"""
    views = {}
    for view_id in (
        "front",
        "left",
        "right",
        "back",
        "three_quarter",
        "face_closeup",
    ):
        views[view_id] = {
            "description": f"{label} {view_id}",
            "positive_prompt": f"{label} {view_id}",
            "negative_prompt": negative,
        }
    return {
        "character_identity": {
            "name": "",
            "species": "unknown",
            "body_description": "unknown",
            "hair": label,
            "eyes": "unknown",
            "face": "unknown",
            "outfit": "unknown",
            "accessories": [],
            "distinctive_features": [],
            "asymmetry": [],
            "unknown_features": [],
        },
        "global_generation_settings": {
            "style": "character sheet",
            "background": "plain",
            "lighting": "even",
            "camera": "ortho",
            "pose": "stand",
            "consistency_rules": [],
        },
        "views": views,
        "validation_checklist": [],
        "uncertainties": [],
        "warnings": [],
    }


class PromptTests(unittest.TestCase):
    """プロンプトエンハンスと Composer を確認する。"""

    def test_valid_json_schema(self) -> None:
        payload = _sheet_payload("girl")
        self.assertEqual(
            validate_prompt_payload(payload)["views"]["front"]["positive_prompt"],
            "girl front",
        )

    def test_invalid_json_detected(self) -> None:
        with self.assertRaises(PromptError):
            validate_prompt_payload(["not", "object"])

    def test_llm_stopped(self) -> None:
        enhancer = PromptEnhancer(
            FakePromptProvider(fail=True),
            SystemPromptManager(_ROOT / "configs" / "prompts" / "enhance_v2.txt"),
        )
        with self.assertRaises(PromptError):
            asyncio.run(enhancer.enhance({"user_input": "silver hair"}))

    def test_user_input_and_lock_and_fixed_prompt(self) -> None:
        composed = PromptComposer().compose(
            {
                "llm_payload": _sheet_payload("a different character"),
                "identity_lock": {"hair_color": "silver hair"},
                "user_input": "looking back",
                "fixed_positive": "masterpiece",
                "fixed_negative": "lowres",
                "auto_negative": True,
                "prompt_format": "hybrid",
            }
        )
        self.assertIn("silver hair", composed["positive_prompt"])
        self.assertIn("looking back", composed["positive_prompt"])
        self.assertIn("masterpiece", composed["positive_prompt"])
        self.assertIn("lowres", composed["negative_prompt"])

    def test_disable_auto_negative(self) -> None:
        composed = PromptComposer().compose(
            {
                "llm_payload": _sheet_payload("cat", negative="blur"),
                "user_input": "cat",
                "auto_negative": False,
            }
        )
        self.assertNotIn("blur", composed["negative_prompt"])


class ImageFlowTests(unittest.TestCase):
    """代役 Provider による生成、LoRA、Character、学習、Multi-view。"""

    def setUp(self) -> None:
        self.config = load_config(_ROOT)
        ensure_storage_dirs(self.config)
        self.db = Database(self.config.storage.runtime / "test_modelforge.sqlite3")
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

    def test_generate_and_history(self) -> None:
        result = asyncio.run(
            self.generation.generate_now(
                {
                    "provider_id": "fake",
                    "positive_prompt": "test",
                    "negative_prompt": "low quality",
                    "seed": 7,
                }
            )
        )
        self.assertEqual(result["status"], "completed")
        self.assertTrue(Path(result["image_path"]).is_file())
        stored = self.generation.get_result(result["result_id"])
        self.assertIsNotNone(stored)
        self.assertEqual(stored["metadata"]["seed"], 7)

    def test_lora_register_weight_and_stack(self) -> None:
        lora_path = self.config.storage.loras / "sample.safetensors"
        lora_path.write_bytes(b"lora")
        first = self.loras.register(str(lora_path), trigger_words=["hero"], weight=0.8)
        second_path = self.config.storage.loras / "sample2.safetensors"
        second_path.write_bytes(b"lora2")
        second = self.loras.register(str(second_path), weight=0.5)
        listed = self.loras.list_loras()
        self.assertGreaterEqual(len(listed), 2)
        compat = self.loras.compatibility(first["lora_id"])
        self.assertEqual(compat["status"], "unknown")
        prepared = self.loras.prepare_stack(
            [
                {"lora_id": first["lora_id"], "enabled": True, "weight": 0.7},
                {"lora_id": second["lora_id"], "enabled": True, "weight": 0.4},
            ],
            {"lora": True},
        )
        self.assertEqual(prepared["lora_stack"][0]["weight"], 0.7)
        self.assertIn("hero", prepared["trigger_words"])

    def test_lora_provider_failure(self) -> None:
        lora_path = self.config.storage.loras / "need.safetensors"
        lora_path.write_bytes(b"lora")
        registered = self.loras.register(str(lora_path))
        with self.assertRaises(ProviderError):
            self.loras.prepare_stack(
                [{"lora_id": registered["lora_id"], "enabled": True, "weight": 1.0}],
                {"lora": False},
            )

    def test_character_lock_reference_multiview(self) -> None:
        profile = self.characters.create("Hero")
        character_id = profile["character_id"]
        locks = self.characters.set_locks(
            character_id,
            {"hair_color": "silver hair", "eye_color": "red eyes"},
        )
        self.assertEqual(locks["hair_color"], "silver hair")
        image_path = self.config.storage.generated / "ref.png"
        write_solid_png(image_path, 512, 512)
        ref = self.characters.add_reference(character_id, str(image_path), approved=True)
        self.assertTrue(ref["approved"])
        multi = MultiViewService(self.db, self.generation, self.characters)
        session = multi.create_session(character_id)
        generated = asyncio.run(
            multi.generate_next(
                session["session_id"],
                {"provider_id": "fake", "positive_prompt": "hero"},
            )
        )
        approved = multi.approve(generated["result_id"], True)
        self.assertEqual(approved["approved"], 1)
        stored = multi.get_session(session["session_id"])
        self.assertEqual(len(stored["results"]), 1)

    def test_training_worker_output_registers_lora(self) -> None:
        image_path = self.config.storage.datasets / "train.png"
        write_solid_png(image_path, 512, 512)
        builder = DatasetBuilder(self.db, self.config)
        report = builder.build([str(image_path)])
        manager = TrainingManager(self.db, self.config, self.gpu, self.loras)
        trainer = write_trainer_script(self.config.storage.runtime / "fake_trainer.py")
        with patch.dict(os.environ, {"MODELFORGE_LORA_TRAINER": str(trainer)}):
            job = manager.start(report["dataset_id"], {})
        self.assertEqual(job["status"], "completed")
        self.assertTrue(job["output_lora_id"])
        cancelled = manager.cancel(job["job_id"])
        # 完了済み学習を cancelled で塗り替えない。
        self.assertEqual(cancelled["status"], "completed")


class ApiTests(unittest.TestCase):
    """API と代役 Provider の疎通。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(create_app())

    def test_providers_and_generate(self) -> None:
        providers = self.client.get("/api/image/providers")
        self.assertEqual(providers.status_code, 200)
        generated = self.client.post(
            "/api/image/generate",
            json={"provider_id": "fake", "positive_prompt": "api"},
        )
        self.assertEqual(generated.status_code, 200)
        job_id = generated.json()["job_id"]
        job = self.client.get(f"/api/image/jobs/{job_id}")
        self.assertEqual(job.status_code, 200)
        cancelled = self.client.post(f"/api/image/jobs/{job_id}/cancel")
        self.assertEqual(cancelled.status_code, 200)
        # 完了済みジョブの状態はキャンセルで塗り替えない。
        self.assertEqual(cancelled.json()["status"], "completed")

    def test_enhance_returns_planner_json(self) -> None:
        with fake_llm():
            response = self.client.post(
                "/api/prompt/enhance",
                json={"user_input": "blue coat"},
            )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIn("blue coat", body["composed"]["positive_prompt"])
        # Planner JSON の必須キーが揃っていることを確認する。
        self.assertIn("character_identity", body["llm"])
        self.assertIn("front", body["llm"]["views"])
        self.assertIn("face_closeup", body["llm"]["views"])
        templates = self.client.get("/api/prompt/templates")
        self.assertEqual(templates.status_code, 200)
        template = templates.json()["templates"][0]
        self.assertEqual(template["version"], "v2")
        self.assertIn("Character Sheet Planner", template["body"])

    def test_checkpoint_path_is_saved_and_used(self) -> None:
        config = load_config(Path(__file__).resolve().parents[1])
        ensure_storage_dirs(config)
        previous = load_ui_prefs(config)
        model = config.storage.models / "path_select_test.safetensors"
        model.write_bytes(b"not-a-real-checkpoint")
        try:
            saved = self.client.put(
                "/api/ui/prefs",
                json={"checkpoint_path": str(model)},
            )
            self.assertEqual(saved.status_code, 200)
            self.assertEqual(saved.json()["checkpoint_path"], str(model.resolve()))
            loaded = self.client.get("/api/ui/prefs")
            self.assertEqual(loaded.json()["checkpoint_path"], str(model.resolve()))
            generated = self.client.post(
                "/api/image/generate",
                json={
                    "provider_id": "fake",
                    "positive_prompt": "path",
                    "checkpoint": str(model),
                },
            )
            self.assertEqual(generated.status_code, 200)
            self.assertEqual(
                generated.json()["metadata"]["checkpoint_path"],
                str(model.resolve()),
            )
        finally:
            if model.exists():
                model.unlink()
            save_ui_prefs(config, previous)

    def test_checkpoint_path_outside_models_is_rejected(self) -> None:
        outside = Path(__file__).resolve()
        response = self.client.post(
            "/api/image/generate",
            json={
                "provider_id": "fake",
                "positive_prompt": "bad-path",
                "checkpoint": str(outside),
            },
        )
        self.assertEqual(response.status_code, 400)

    def test_llm_path_is_saved(self) -> None:
        config = load_config(Path(__file__).resolve().parents[1])
        ensure_storage_dirs(config)
        previous = load_ui_prefs(config)
        model = config.storage.llm / "path_select_test.gguf"
        model.write_bytes(b"GGUF")
        try:
            saved = self.client.put(
                "/api/ui/prefs",
                json={"llm_model_path": str(model)},
            )
            self.assertEqual(saved.status_code, 200)
            self.assertEqual(saved.json()["llm_model_path"], str(model.resolve()))
            status = self.client.get("/api/llm/status")
            self.assertEqual(status.status_code, 200)
            self.assertEqual(
                status.json()["model"]["model_path"],
                str(model.resolve()),
            )
        finally:
            if model.exists():
                model.unlink()
            save_ui_prefs(config, previous)

    def test_forge_unavailable_is_explicit(self) -> None:
        status = self.client.get("/api/image/providers/forge/status")
        self.assertEqual(status.status_code, 200)
        self.assertIn("available", status.json())


if __name__ == "__main__":
    unittest.main()
