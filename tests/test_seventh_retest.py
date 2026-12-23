"""再テスト第7回の残件。実モデル・実GPU・実Blenderは使わない。"""

from __future__ import annotations

import base64
import json
import os
import signal
import socket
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
from modelforge.config import load_config
from modelforge.env_settings import mask_url_credentials, save_env_settings
from modelforge.errors import ConfigError
from modelforge.procutil import (
    attach_process_group,
    kill_process_tree,
    process_group_kwargs,
    process_group_stopped,
    request_cancel,
)
from modelforge.prompt.composer import PromptComposer
from modelforge.storage import ensure_storage_dirs
from modelforge.threed.meshutil import inspect_mesh
from tests.samples import write_cube_fbx, write_cube_glb

_ROOT = Path(__file__).resolve().parents[1]


def _pid_alive(pid: int) -> bool:
    """指定 PID が生きているかを返す。ゾンビは生存とみなさない。"""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        exit_code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return int(exit_code.value) == 259
    try:
        with open(f"/proc/{int(pid)}/stat", encoding="utf-8") as handle:
            stat = handle.read()
        close = stat.rfind(")")
        state = stat[close + 2 :].split()[0]
        # ゾンビは kill(pid, 0) が成功しても生きていない。
        if state == "Z":
            return False
    except OSError:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _rewrite_glb(path: Path, mutator) -> None:
    """既存 GLB の JSON だけを書き換える。"""
    data = path.read_bytes()
    chunk_len = struct.unpack_from("<I", data, 12)[0]
    payload = json.loads(data[20 : 20 + chunk_len].decode("utf-8"))
    mutator(payload)
    json_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * json_pad
    rest = data[20 + chunk_len :]
    header = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(json_bytes) + len(rest))
    path.write_bytes(header + struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes + rest)


def _lan_host() -> str:
    """このマシンのループバック以外の Host 候補を返す。"""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        address = sock.getsockname()[0]
        sock.close()
        if address and not address.startswith("127."):
            return address
    except OSError:
        pass
    hostname = socket.gethostname().strip().lower()
    return hostname


class SeventhProcessTests(unittest.TestCase):
    """#7 subreaper、ゾンビ回収、二重 fork、PID 再利用。"""

    def test_killed_child_is_reaped_and_reported_stopped(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX の waitpid / ゾンビ回収は Linux で確認する")
        marker = _ROOT / "runtime" / f"seventh_child_{uuid4().hex}.pid"
        marker.parent.mkdir(parents=True, exist_ok=True)
        child_code = (
            "import signal, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "time.sleep(30)\n"
        )
        parent_code = (
            "import subprocess, sys, time\n"
            f"child = subprocess.Popen([sys.executable, '-c', {child_code!r}])\n"
            f"open(r'{marker}', 'w', encoding='utf-8').write(str(child.pid))\n"
            "time.sleep(30)\n"
        )
        process = subprocess.Popen(
            [sys.executable, "-c", parent_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            **process_group_kwargs(),
        )
        attach_process_group(process)
        child_pid = 0
        try:
            for _ in range(50):
                if marker.is_file() and marker.read_text(encoding="utf-8").strip():
                    child_pid = int(marker.read_text(encoding="utf-8").strip())
                    break
                time.sleep(0.1)
            self.assertGreater(child_pid, 0)
            process.terminate()
            process.wait(timeout=5)
            self.assertTrue(_pid_alive(child_pid))
            kill_process_tree(process)
            deadline = time.time() + 5
            while time.time() < deadline and _pid_alive(child_pid):
                time.sleep(0.05)
            # 殺した子孫がゾンビのまま残ると stopped が永遠に False になる。
            self.assertFalse(_pid_alive(child_pid))
            self.assertTrue(process_group_stopped(process))
            self.assertFalse(Path(f"/proc/{child_pid}").exists())
        finally:
            request_cancel(process)
            if child_pid and _pid_alive(child_pid):
                os.kill(child_pid, signal.SIGKILL)
            if process.stdout:
                process.stdout.close()
            if process.stderr:
                process.stderr.close()
            if marker.exists():
                marker.unlink()

    def test_double_fork_grandchild_is_not_reported_stopped(self) -> None:
        if os.name == "nt":
            self.skipTest("二重 fork の追跡は Linux で確認する")
        marker = _ROOT / "runtime" / f"seventh_daemon_{uuid4().hex}.pid"
        marker.parent.mkdir(parents=True, exist_ok=True)
        grandchild = (
            "import os, signal, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "os.setsid()\n"
            f"open(r'{marker}', 'w', encoding='utf-8').write(str(os.getpid()))\n"
            "time.sleep(20)\n"
        )
        parent_code = (
            "import os, sys, time\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    os.setsid()\n"
            "    pid2 = os.fork()\n"
            "    if pid2 == 0:\n"
            f"        exec({grandchild!r})\n"
            "    os._exit(0)\n"
            "time.sleep(0.2)\n"
        )
        process = subprocess.Popen(
            [sys.executable, "-c", parent_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            **process_group_kwargs(),
        )
        attach_process_group(process)
        child_pid = 0
        try:
            process.wait(timeout=5)
            for _ in range(50):
                if marker.is_file() and marker.read_text(encoding="utf-8").strip():
                    child_pid = int(marker.read_text(encoding="utf-8").strip())
                    break
                time.sleep(0.05)
            self.assertGreater(child_pid, 0)
            self.assertTrue(_pid_alive(child_pid))
            # 孫が生きているのに stopped=True と誤申告しない。
            self.assertFalse(process_group_stopped(process))
            stopped = request_cancel(process)
            if _pid_alive(child_pid):
                self.assertFalse(stopped)
        finally:
            request_cancel(process)
            if child_pid and _pid_alive(child_pid):
                os.kill(child_pid, signal.SIGKILL)
            if process.stdout:
                process.stdout.close()
            if process.stderr:
                process.stderr.close()
            if marker.exists():
                marker.unlink()

    def test_pid_reuse_does_not_kill_unrelated_process(self) -> None:
        if os.name == "nt":
            self.skipTest("開始時刻照合は POSIX で確認する")
        victim = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(20)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        worker = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(20)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            **process_group_kwargs(),
        )
        attach_process_group(worker)
        try:
            starts = getattr(worker, "_mf_seen_starts")
            seen = getattr(worker, "_mf_seen_pids")
            # 記録済み PID が再利用された想定で、開始時刻だけ別人にする。
            seen.add(int(victim.pid))
            starts[int(victim.pid)] = "1"
            kill_process_tree(worker, grace_seconds=0)
            self.assertIsNone(victim.poll())
            self.assertTrue(_pid_alive(int(victim.pid)))
        finally:
            if victim.poll() is None:
                victim.kill()
            victim.wait(timeout=5)
            request_cancel(worker)
            for proc in (victim, worker):
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()


class SeventhEnvHostTests(unittest.TestCase):
    """#16 Host 許可、マスク再保存、不正 URL。"""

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
        self._previous_bind = os.environ.get("MODELFORGE_BIND_HOST")
        os.environ.pop("MODELFORGE_API_TOKEN", None)
        os.environ.pop("MODELFORGE_BIND_HOST", None)

    def tearDown(self) -> None:
        if self._previous_token is None:
            os.environ.pop("MODELFORGE_API_TOKEN", None)
        else:
            os.environ["MODELFORGE_API_TOKEN"] = self._previous_token
        if self._previous_bind is None:
            os.environ.pop("MODELFORGE_BIND_HOST", None)
        else:
            os.environ["MODELFORGE_BIND_HOST"] = self._previous_bind
        os.environ.pop("MODELFORGE_FORGE_URL", None)
        os.environ.pop("MODELFORGE_LLM_BASE_URL", None)
        self.env_patch.stop()
        self.temp.cleanup()

    def test_external_bind_allows_lan_host_with_token(self) -> None:
        lan = _lan_host()
        if not lan or lan in {"127.0.0.1", "localhost", "::1"}:
            self.skipTest("LAN Host を特定できない環境")
        os.environ["MODELFORGE_API_TOKEN"] = "lan-token"
        os.environ["MODELFORGE_BIND_HOST"] = "0.0.0.0"
        client = TestClient(create_app())
        allowed = client.get(
            "/api/env",
            headers={"Host": f"{lan}:8765", "X-ModelForge-Token": "lan-token"},
        )
        self.assertNotEqual(allowed.status_code, 400, allowed.text)
        self.assertEqual(allowed.status_code, 200)
        evil = client.get(
            "/api/env",
            headers={"Host": "evil.example", "X-ModelForge-Token": "lan-token"},
        )
        self.assertEqual(evil.status_code, 400)

    def test_masked_url_resave_keeps_credentials(self) -> None:
        config = load_config(_ROOT)
        save_env_settings(
            config,
            {"MODELFORGE_FORGE_URL": "http://alice:secret@127.0.0.1:7860"},
        )
        masked = mask_url_credentials("http://alice:secret@127.0.0.1:7860")
        self.assertEqual(masked, "http://alice:***@127.0.0.1:7860")
        save_env_settings(config, {"MODELFORGE_FORGE_URL": masked})
        text = self.env_path.read_text(encoding="utf-8")
        self.assertIn("alice:secret@", text)
        self.assertNotIn("alice:***@", text)
        self.assertEqual(
            os.environ.get("MODELFORGE_FORGE_URL"),
            "http://alice:secret@127.0.0.1:7860",
        )

    def test_invalid_port_url_is_rejected_before_save(self) -> None:
        config = load_config(_ROOT)
        save_env_settings(config, {"MODELFORGE_FORGE_URL": "http://127.0.0.1:7860"})
        with self.assertRaises(ConfigError):
            save_env_settings(
                config,
                {"MODELFORGE_FORGE_URL": "http://127.0.0.1:99999"},
            )
        text = self.env_path.read_text(encoding="utf-8")
        self.assertIn("MODELFORGE_FORGE_URL=http://127.0.0.1:7860", text)
        self.assertNotIn("99999", text)
        client = TestClient(create_app())
        html = client.get("/").text
        csrf = html.split('name="modelforge-env-csrf" content="', 1)[1].split('"', 1)[0]
        denied = client.put(
            "/api/env",
            json={"values": {"MODELFORGE_LLM_BASE_URL": "http://127.0.0.1:99999/v1"}},
            headers={"X-ModelForge-Env-Csrf": csrf},
        )
        self.assertEqual(denied.status_code, 400)
        saved = self.env_path.read_text(encoding="utf-8")
        self.assertNotIn("99999", saved)


class SeventhPromptMeshTests(unittest.TestCase):
    """#9 残パターンと #10 実体突合せ。"""

    def setUp(self) -> None:
        self.config = load_config(_ROOT)
        ensure_storage_dirs(self.config)

    def test_remaining_identity_lock_conflicts_are_dropped(self) -> None:
        composer = PromptComposer()
        outfit = composer.compose(
            {
                "identity_lock": {"outfit": "red dress"},
                "user_input": "blue dress, looking left",
            }
        )
        self.assertNotIn("blue dress", outfit["positive_prompt"])
        accessory = composer.compose(
            {
                "identity_lock": {"accessories": ["glasses"]},
                "user_input": "gold necklace, looking left",
            }
        )
        self.assertNotIn("gold necklace", accessory["positive_prompt"])
        negated = composer.compose(
            {
                "identity_lock": {"accessories": ["earrings"]},
                "user_input": "no earrings, looking left",
            }
        )
        self.assertNotIn("no earrings", negated["positive_prompt"])
        colors = composer.compose(
            {
                "identity_lock": {
                    "hair_color": "red hair",
                    "eye_color": "green eyes",
                    "hairstyle": "short hair",
                },
                "user_input": "magenta hair, turquoise eyes, 長い髪, looking left",
            }
        )
        self.assertNotIn("magenta hair", colors["positive_prompt"])
        self.assertNotIn("turquoise eyes", colors["positive_prompt"])
        self.assertNotIn("長い髪", colors["positive_prompt"])
        negative = composer.compose(
            {
                "identity_lock": {
                    "outfit": "black coat",
                    "hairstyle": "long hair",
                    "body": "slim",
                    "accessories": ["glasses"],
                },
                "user_input": "portrait",
                "fixed_negative": "black coat, long hair, slim body, glasses, extra fingers",
            }
        )
        self.assertNotIn("black coat", negative["negative_prompt"])
        self.assertNotIn("long hair", negative["negative_prompt"])
        self.assertNotIn("slim body", negative["negative_prompt"])
        self.assertNotIn("glasses", negative["negative_prompt"])
        self.assertIn("extra fingers", negative["negative_prompt"])

    def test_mesh_payload_lies_and_scientific_fbx(self) -> None:
        raw = b"abc"
        encoded = base64.b64encode(raw).decode("ascii")
        gltf = self.config.storage.runtime / f"datauri_{uuid4().hex}.gltf"
        gltf.write_text(
            json.dumps(
                {
                    "asset": {"version": "2.0"},
                    "buffers": [
                        {
                            "uri": "data:application/octet-stream;base64," + encoded,
                            "byteLength": 1800,
                        }
                    ],
                    "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 1800}],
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
        bare = self.config.storage.runtime / f"noview_{uuid4().hex}.gltf"
        bare.write_text(
            json.dumps(
                {
                    "asset": {"version": "2.0"},
                    "buffers": [{"uri": "data:application/octet-stream;base64,AAAA", "byteLength": 3}],
                    "accessors": [
                        {
                            "componentType": 5126,
                            "count": 100000,
                            "type": "VEC3",
                        }
                    ],
                    "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
                }
            ),
            encoding="utf-8",
        )
        self.assertFalse(inspect_mesh(bare)["has_mesh"])
        glb = self.config.storage.runtime / f"oob_{uuid4().hex}.glb"
        stats = write_cube_glb(glb)
        self.assertTrue(stats["has_mesh"])
        data = bytearray(glb.read_bytes())
        chunk_len = struct.unpack_from("<I", data, 12)[0]
        json_end = 20 + chunk_len
        bin_len = struct.unpack_from("<I", data, json_end)[0]
        # index 配列の先頭を頂点数の外へ書き換える。
        idx_offset = json_end + 8 + 96
        struct.pack_into("<H", data, idx_offset, 99)
        glb.write_bytes(bytes(data))
        self.assertGreater(bin_len, 0)
        self.assertFalse(inspect_mesh(glb)["has_mesh"])
        fbx = self.config.storage.runtime / f"sci_{uuid4().hex}.fbx"
        write_cube_fbx(fbx)
        text = fbx.read_text(encoding="utf-8")
        sci = text.replace(
            "a: -50,-50,-50,50,-50,-50,50,50,-50,-50,50,-50,-50,-50,50,50,-50,50,50,50,50,-50,50,50",
            "a: -5.0e1,-5.0e1,-5.0e1,5.0e1,-5.0e1,-5.0e1,5.0e1,5.0e1,-5.0e1,-5.0e1,5.0e1,-5.0e1,-5.0e1,-5.0e1,5.0e1,5.0e1,-5.0e1,5.0e1,5.0e1,5.0e1,5.0e1,-5.0e1,5.0e1,5.0e1",
        )
        fbx.write_text(sci, encoding="utf-8")
        self.assertTrue(inspect_mesh(fbx)["has_mesh"])
        second = self.config.storage.runtime / f"geom2_{uuid4().hex}.fbx"
        write_cube_fbx(second)
        broken = second.read_text(encoding="utf-8").replace(
            "    Model: 1001",
            '    Geometry: 1002, "Geometry::Broken", "Mesh" {\n'
            "        Vertices: *24 {\n"
            "            a: 0,0,0\n"
            "        }\n"
            "        PolygonVertexIndex: *4 {\n"
            "            a: 0,1,2,-4\n"
            "        }\n"
            "    }\n"
            "    Model: 1001",
        )
        second.write_text(broken, encoding="utf-8")
        self.assertFalse(inspect_mesh(second)["has_mesh"])
        obj = self.config.storage.runtime / f"oob_{uuid4().hex}.obj"
        obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 99\n", encoding="utf-8")
        self.assertFalse(inspect_mesh(obj)["has_mesh"])
        fbx_oob = self.config.storage.runtime / f"fbxoob_{uuid4().hex}.fbx"
        write_cube_fbx(fbx_oob)
        oob_text = fbx_oob.read_text(encoding="utf-8").replace(
            "a: 0,1,2,-4",
            "a: 0,1,2,-99",
        )
        fbx_oob.write_text(oob_text, encoding="utf-8")
        self.assertFalse(inspect_mesh(fbx_oob)["has_mesh"])


if __name__ == "__main__":
    unittest.main()
