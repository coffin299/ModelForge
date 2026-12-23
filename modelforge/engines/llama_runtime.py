"""ModelForge が起動する llama-server の寿命管理。"""

from __future__ import annotations

import os
import socket
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from modelforge.config import AppConfig
from modelforge.errors import ProviderError
from modelforge.procutil import (
    attach_process_group,
    kill_process_tree,
    process_group_kwargs,
)

# プロセス全体で 1 つだけ持つ。Provider インスタンスが変わっても同じサーバを使う。
_RUNTIME: LlamaRuntime | None = None


def get_llama_runtime() -> LlamaRuntime:
    """共有の llama ランタイムを返す。"""
    global _RUNTIME
    # 初回だけ作る。
    if _RUNTIME is None:
        _RUNTIME = LlamaRuntime()
    return _RUNTIME


class LlamaRuntime:
    """自分で起動した llama-server だけを開始・停止する。"""

    def __init__(self) -> None:
        self.process: subprocess.Popen[str] | None = None
        self.base_url = ""
        self.model_path = ""
        self.executable = ""
        # 子プロセスのログハンドル。停止時に閉じる。
        self._log_handle: Any = None

    def is_running(self) -> bool:
        """管理中サーバが生きているかを返す。"""
        return self.process is not None and self.process.poll() is None

    def discover_executable(self, config: AppConfig) -> Path | None:
        """環境変数、導入先、PATH の順で llama-server を探す。"""
        override = os.environ.get("MODELFORGE_LLAMA_SERVER", "").strip()
        # 明示指定があれば、その実在ファイルだけを使う。
        if override:
            path = Path(override)
            return path if path.is_file() else None
        root = config.storage.runtime / "engines" / "llama.cpp"
        names = ("llama-server.exe", "llama-server")
        if root.is_dir():
            for name in names:
                matches = list(root.rglob(name))
                # 最初に見つかった実行ファイルを使う。
                if matches:
                    return matches[0]
        # PATH 上の llama-server も許可する。
        from shutil import which

        found = which("llama-server")
        return Path(found) if found else None

    def server_reachable(self, base_url: str, timeout_seconds: float = 1.5) -> bool:
        """OpenAI 互換 URL が応答するかを返す。"""
        try:
            response = requests.get(
                f"{base_url.rstrip('/')}/models",
                timeout=timeout_seconds,
            )
            return response.status_code < 500
        except requests.RequestException:
            return False

    def ensure_started(
        self,
        config: AppConfig,
        model_path: str | None,
        preferred_url: str,
    ) -> str:
        """既存サーバが無ければ、選択中 GGUF で llama-server を起動する。"""
        gguf = Path(str(model_path or ""))
        wanted = str(gguf.resolve()) if gguf.is_file() else ""
        # 同じ GGUF で自分が起動済みなら、そのサーバを再利用する。
        if self.is_running() and self.base_url and self.model_path == wanted:
            if self.server_reachable(self.base_url):
                return self.base_url
        # 別モデルや死んだ管理プロセスは、次の起動前に止める。
        if self.is_running():
            self.stop()
        # 既に誰かが上げているサーバは、止めずにそのまま使う。
        if self.server_reachable(preferred_url):
            return preferred_url.rstrip("/")
        # GGUF が無いとローカル起動できない。
        if not gguf.is_file() or gguf.suffix.lower() != ".gguf":
            raise ProviderError(
                "ローカル LLM を起動するには、存在する GGUF パスが必要です。"
            )
        executable = self.discover_executable(config)
        if executable is None:
            raise ProviderError(
                "llama-server が見つかりません。設定画面からローカル推論エンジンを導入してください。"
            )
        port = _free_port(_preferred_port(preferred_url))
        host = "127.0.0.1"
        gpu_layers = "99" if _gpu_available() else "0"
        command = [
            str(executable),
            "-m",
            str(gguf),
            "--host",
            host,
            "--port",
            str(port),
            "-ngl",
            gpu_layers,
        ]
        log_path = config.storage.runtime / "engines" / "llama-server.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = log_path.open("a", encoding="utf-8")
        process = subprocess.Popen(
            command,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            **process_group_kwargs(),
        )
        attach_process_group(process)
        self.process = process
        self._log_handle = log_handle
        self.model_path = str(gguf.resolve())
        self.executable = str(executable)
        self.base_url = f"http://{host}:{port}/v1"
        # 大きい GGUF の初回ロードに備え、待ち時間を長めにする。
        deadline = time.time() + 180
        while time.time() < deadline:
            if process.poll() is not None:
                self.process = None
                # 異常終了でもログハンドルを残さない。
                if self._log_handle is not None:
                    self._log_handle.close()
                    self._log_handle = None
                raise ProviderError("llama-server が起動直後に終了しました。")
            if self.server_reachable(self.base_url, timeout_seconds=1):
                return self.base_url
            time.sleep(0.4)
        self.stop()
        raise ProviderError("llama-server の起動待ちが時間切れです。")

    def stop(self) -> bool:
        """自分が起動したサーバだけを止める。"""
        process = self.process
        # 管理対象が無ければ、外部サーバは触らない。
        if process is None:
            return True
        stopped = kill_process_tree(process)
        self.process = None
        self.base_url = ""
        self.model_path = ""
        # 子が終わったあとでログを閉じる。
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None
        return bool(stopped)


def diffusers_python(config: AppConfig) -> Path | None:
    """Diffusers Worker 用の独立 Python を返す。"""
    override = os.environ.get("MODELFORGE_DIFFUSERS_PYTHON", "").strip()
    # 明示指定があれば、その実在ファイルだけを使う。
    if override:
        path = Path(override)
        return path if path.is_file() else None
    if os.name == "nt":
        candidate = (
            config.storage.runtime / "engines" / "diffusers-venv" / "Scripts" / "python.exe"
        )
    else:
        candidate = (
            config.storage.runtime / "engines" / "diffusers-venv" / "bin" / "python"
        )
    return candidate if candidate.is_file() else None


def _preferred_port(base_url: str) -> int:
    """設定 URL のポートを返す。無ければ 8080。"""
    parsed = urlparse(base_url)
    return int(parsed.port or 8080)


def _free_port(preferred: int) -> int:
    """希望ポートが空いていれば使い、埋まっていれば空きポートを取る。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])


def _gpu_available() -> bool:
    """nvidia-smi が実測できるときだけ GPU オフロードする。"""
    from modelforge.gpu.manager import GpuResourceManager

    return GpuResourceManager().snapshot().available


def engine_paths(config: AppConfig) -> dict[str, Any]:
    """導入先ディレクトリを返す。"""
    root = config.storage.runtime / "engines"
    return {
        "root": root,
        "llama": root / "llama.cpp",
        "diffusers_venv": root / "diffusers-venv",
    }
