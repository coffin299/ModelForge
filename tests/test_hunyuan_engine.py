"""Hunyuan3D 実行環境の導入と、Worker の起動条件の回帰テスト。"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from modelforge.config import load_config
from modelforge.engines import setup
from modelforge.engines.guards import HUNYUAN_SOURCE_PREFIX, validate_source_url
from modelforge.errors import ConfigError, DownloadError
from modelforge.threed.providers import hunyuan as hunyuan_provider

_ROOT = Path(__file__).resolve().parents[1]
_ENGINES = _ROOT / "modelforge" / "engines"


class PinnedFileTests(unittest.TestCase):
    """固定ファイルがすべて SHA-256 を持つことを確認する。"""

    def test_locks_have_hashes(self) -> None:
        for name in ("hunyuan-lock.txt", "torchvision-lock.txt"):
            lines = [
                line
                for line in (_ENGINES / name).read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#")
            ]
            self.assertTrue(lines)
            for line in lines:
                self.assertRegex(line, r"==\S+.* --hash=sha256:[0-9a-f]{64}")

    def test_windows_runtime_needed_by_pymeshlab_is_locked(self) -> None:
        # pymeshlab は Windows 版の依存情報にだけ msvc-runtime を持つ。
        text = (_ENGINES / "hunyuan-lock.txt").read_text(encoding="utf-8")
        self.assertRegex(text, r"(?m)^msvc-runtime==\S+ ; sys_platform == 'win32' ")

    def test_source_manifest_lists_the_pipeline(self) -> None:
        entries = setup._hunyuan_manifest()
        paths = {path for _digest, _size, path in entries}
        self.assertIn("hy3dgen/shapegen/pipelines.py", paths)
        self.assertIn("LICENSE", paths)
        for digest, size, path in entries:
            self.assertTrue(re.fullmatch(r"[0-9a-f]{64}", digest), path)
            self.assertGreater(size, 0)
            validate_source_url(HUNYUAN_SOURCE_PREFIX + path)

    def test_other_sources_are_rejected(self) -> None:
        for url in (
            "https://raw.githubusercontent.com/evil/repo/main/a.py",
            HUNYUAN_SOURCE_PREFIX + "../other/a.py",
        ):
            with self.assertRaises(DownloadError):
                validate_source_url(url)


class InstallTests(unittest.TestCase):
    """導入の条件と、固定内容だけを入れることを確認する。"""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        config = load_config(_ROOT)
        self.config = replace(
            config,
            storage=replace(config.storage, runtime=Path(self.temp.name)),
            download=replace(config.download, retries=1),
        )
        self.env = patch.dict(
            os.environ,
            {"MODELFORGE_HUNYUAN3D_PYTHON": "", "MODELFORGE_HUNYUAN3D_ROOT": ""},
        )
        self.env.start()

    def tearDown(self) -> None:
        self.env.stop()
        self.temp.cleanup()

    def _gpu(self, available: bool):
        snapshot = type("Snapshot", (), {"available": available})()
        return patch.object(
            setup.GpuResourceManager, "snapshot", return_value=snapshot
        )

    def test_gpu_is_required(self) -> None:
        with self._gpu(False), self.assertRaisesRegex(ConfigError, "NVIDIA"):
            setup._install_hunyuan(self.config)

    def test_venv_uses_only_pinned_files(self) -> None:
        commands: list[list[str]] = []
        python = Path(self.temp.name) / "venv" / "python.exe"
        with self._gpu(True), \
                patch.object(setup, "_install_hunyuan_source", return_value=True), \
                patch.object(setup, "hunyuan_python", return_value=python), \
                patch.object(setup, "_assert_isolated_python"), \
                patch.object(setup, "_hunyuan_importable", return_value=True), \
                patch.object(setup, "_run_pip", commands.append):
            result = setup._install_hunyuan(self.config)
        self.assertTrue(result["modified"])
        requirements = [
            [Path(arg.split("=", 1)[1]).name for arg in command
             if arg.startswith("--requirement=")]
            for command in commands
        ]
        self.assertEqual(
            requirements,
            [["torch-lock.txt", "torchvision-lock.txt"], ["hunyuan-lock.txt"]],
        )
        for command in commands:
            self.assertIn("--require-hashes", command)
            self.assertIn("--no-deps", command)

    def test_source_is_verified_before_use(self) -> None:
        def tampered(url: str, destination: Path, **_kwargs) -> Path:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"tampered")
            return destination

        with patch.object(setup, "download_http", tampered), \
                self.assertRaises(DownloadError):
            setup._install_hunyuan_source(self.config)
        self.assertFalse((Path(self.temp.name) / "engines" / "hunyuan3d-src").exists())

    def test_verified_source_is_installed_once(self) -> None:
        content = b"print('ok')\n"
        manifest = Path(self.temp.name) / "manifest.txt"
        digest = hashlib.sha256(content).hexdigest()
        manifest.write_text(f"{digest} {len(content)} hy3dgen/a.py\n", "utf-8")
        calls: list[str] = []

        def fake(url: str, destination: Path, **_kwargs) -> Path:
            calls.append(url)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
            return destination

        with patch.object(setup, "_HUNYUAN_SOURCE_FILE", manifest), \
                patch.object(setup, "download_http", fake):
            self.assertTrue(setup._install_hunyuan_source(self.config))
            self.assertFalse(setup._install_hunyuan_source(self.config))
        self.assertEqual(calls, [HUNYUAN_SOURCE_PREFIX + "hy3dgen/a.py"])

    def test_missing_engine_points_to_settings(self) -> None:
        with patch.object(hunyuan_provider, "load_config", return_value=self.config):
            provider = hunyuan_provider.Hunyuan3DProvider(
                Path(self.temp.name), Path(self.temp.name)
            )
            status = asyncio.run(provider.get_status())
        self.assertFalse(status["available"])
        self.assertIn("3D 生成エンジン", status["detail"])


if __name__ == "__main__":
    unittest.main()
