"""ModelForge が起動する llama-server の寿命管理。"""

from __future__ import annotations

import os
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from modelforge.config import AppConfig
from modelforge.engines.guards import is_llama_server_executable, is_worker_python
from modelforge.errors import ProviderError
from modelforge.procutil import (
    attach_process_group,
    kill_process_tree,
    process_group_kwargs,
)

# プロセス全体で 1 つだけ持つ。Provider インスタンスが変わっても同じサーバを使う。
_RUNTIME: LlamaRuntime | None = None
_RUNTIME_GUARD = threading.Lock()


def get_llama_runtime() -> LlamaRuntime:
    """共有の llama ランタイムを返す。"""
    global _RUNTIME
    with _RUNTIME_GUARD:
        # 並行呼び出しでも 2 つ作らない。
        if _RUNTIME is None:
            _RUNTIME = LlamaRuntime()
        return _RUNTIME


def llm_auth_headers() -> dict[str, str]:
    """LLM サーバ向けの認証ヘッダ。キーが無ければ空。"""
    api_key = os.environ.get("MODELFORGE_LLM_API_KEY", "").strip()
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def is_models_response(response: Any) -> bool:
    """OpenAI 互換の /models 応答だけを LLM サーバとみなす。"""
    # 404 や別サービスの応答は LLM サーバではない。
    if not 200 <= response.status_code < 300:
        return False
    try:
        payload = response.json()
    except ValueError:
        return False
    return isinstance(payload, dict) and ("data" in payload or "models" in payload)


def served_model_ids(response: Any) -> list[str]:
    """/models 応答のモデル ID を返す。形式が崩れていれば空。"""
    try:
        payload = response.json()
    except ValueError:
        return []
    if not isinstance(payload, dict):
        return []
    # OpenAI 互換は data、llama-server は models も返す。
    entries = payload.get("data") if "data" in payload else payload.get("models")
    if not isinstance(entries, list):
        return []
    found: list[str] = []
    for entry in entries:
        # 辞書以外が混じる応答は信用しない。
        if not isinstance(entry, dict):
            return []
        value = entry.get("id") or entry.get("model") or entry.get("name")
        # 文字列の ID だけを数える。
        if isinstance(value, str) and value.strip():
            found.append(value)
    return found


def match_model_id(model_ids: list[str], expected: str) -> str | None:
    """指定モデルと一致する ID を返す。パスと .gguf の違いは無視する。"""
    wanted = _model_key(expected)
    if not wanted:
        return None
    for model_id in model_ids:
        if _model_key(model_id) == wanted:
            return model_id
    return None


def _model_key(value: str) -> str:
    """モデル ID を比較用の短い名前にそろえる。"""
    # Windows のパス区切りも含め、末尾の名前だけを比べる。
    name = str(value or "").strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()
    return name.removesuffix(".gguf")


class LlamaRuntime:
    """自分で起動した llama-server だけを開始・停止する。"""

    def __init__(self) -> None:
        self.process: subprocess.Popen[str] | None = None
        self.base_url = ""
        self.model_path = ""
        self.executable = ""
        # 子プロセスのログハンドル。停止時に閉じる。
        self._log_handle: Any = None
        # 起動と停止を直列化し、並行呼び出しで二重起動しない。
        self._lock = threading.RLock()
        # 停止要求の世代。起動中の処理へ中止を伝える。
        self._stop_generation = 0

    def is_running(self) -> bool:
        """管理中サーバが生きているかを返す。"""
        return self.process is not None and self.process.poll() is None

    def has_managed_process(self) -> bool:
        """停止を確認できていない管理プロセスがあるかを返す。"""
        return self.process is not None

    def start_ticket(self) -> int:
        """起動要求の時点を記録する。以後の停止要求で無効になる。"""
        return self._stop_generation

    def request_stop(self) -> None:
        """起動待ち中の処理へ中止を伝える。"""
        self._stop_generation += 1

    def discover_executable(self, config: AppConfig) -> Path | None:
        """環境変数、導入先、PATH の順で llama-server を探す。"""
        override = os.environ.get("MODELFORGE_LLAMA_SERVER", "").strip()
        # 明示指定があれば、そのファイルだけを使う。名前が違えば拒否する。
        if override:
            path = Path(override)
            return path if is_llama_server_executable(path) else None
        root = config.storage.runtime / "engines" / "llama.cpp"
        names = ("llama-server.exe", "llama-server")
        if root.is_dir():
            for name in names:
                matches = list(root.rglob(name))
                # 最初に見つかった実行ファイルを使う。
                if matches:
                    return matches[0]
        # PATH 上の llama-server も、同じ名前規則で許可する。
        from shutil import which

        found = which("llama-server")
        if found and is_llama_server_executable(Path(found)):
            return Path(found)
        return None

    def server_reachable(self, base_url: str, timeout_seconds: float = 1.5) -> bool:
        """OpenAI 互換の LLM サーバが応答するかを返す。"""
        try:
            response = requests.get(
                f"{base_url.rstrip('/')}/models",
                headers=llm_auth_headers(),
                timeout=timeout_seconds,
            )
        except requests.RequestException:
            return False
        return is_models_response(response)

    def ensure_started(
        self,
        config: AppConfig,
        model_path: str | None,
        preferred_url: str,
        ticket: int | None = None,
    ) -> str:
        """既存サーバが無ければ、選択中 GGUF で llama-server を起動する。"""
        if ticket is None:
            ticket = self.start_ticket()
        with self._lock:
            # ロック待ち中に停止や中止が来ていれば起動しない。
            self._raise_if_stop_requested(ticket)
            return self._ensure_started_locked(config, model_path, preferred_url, ticket)

    def stop(self) -> bool:
        """自分が起動したサーバだけを止める。止められなければ記録を残す。"""
        # 起動待ち中の処理がロックを持っていても、先に中止させる。
        self.request_stop()
        with self._lock:
            return self._stop_locked()

    def _ensure_started_locked(
        self,
        config: AppConfig,
        model_path: str | None,
        preferred_url: str,
        ticket: int,
    ) -> str:
        """ロック保持中の起動本体。"""
        gguf = Path(str(model_path or ""))
        wanted = str(gguf.resolve()) if gguf.is_file() else ""
        if self.process is not None:
            # 同じ GGUF で応答中なら、そのサーバを再利用する。
            if (
                self.is_running()
                and self.base_url
                and self.model_path == wanted
                and self.server_reachable(self.base_url)
            ):
                return self.base_url
            # 別モデルや残存プロセスは、停止を確認できてから次へ進む。
            if not self._stop_locked():
                raise ProviderError(
                    "既存の llama-server を停止できないため、新しいサーバを起動しません。"
                )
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
            # このアプリは 1 件ずつ送るので、スロットは 1 つにする。
            "-np",
            "1",
        ]
        context_size = config.image.llm_context_size
        # 未指定だとモデル最大長の KV キャッシュで VRAM が溢れ、極端に遅くなる。
        if context_size:
            command += ["-c", str(context_size)]
        log_path = config.storage.runtime / "engines" / "llama-server.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = log_path.open("a", encoding="utf-8")
        try:
            process = subprocess.Popen(
                command,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
                **process_group_kwargs(),
            )
        except OSError as exc:
            log_handle.close()
            raise ProviderError(f"llama-server を起動できません: {exc}") from exc
        # 追跡登録より先に記録し、途中で失敗しても停止できるようにする。
        self.process = process
        self._log_handle = log_handle
        self.model_path = str(gguf.resolve())
        self.executable = str(executable)
        self.base_url = f"http://{host}:{port}/v1"
        attach_process_group(process)
        return self._wait_until_ready(process, ticket)

    def _wait_until_ready(self, process: subprocess.Popen[str], ticket: int) -> str:
        """応答するまで待つ。中止、異常終了、時間切れは停止してから失敗にする。"""
        # 大きい GGUF の初回ロードに備え、待ち時間を長めにする。
        deadline = time.time() + 180
        while time.time() < deadline:
            if self._stop_generation != ticket:
                self._stop_locked()
                raise ProviderError("llama-server の起動はキャンセルされました。")
            if process.poll() is not None:
                self._stop_locked()
                raise ProviderError("llama-server が起動直後に終了しました。")
            if self.server_reachable(self.base_url, timeout_seconds=1):
                return self.base_url
            time.sleep(0.4)
        self._stop_locked()
        raise ProviderError("llama-server の起動待ちが時間切れです。")

    def _raise_if_stop_requested(self, ticket: int) -> None:
        """起動要求より後に停止要求があれば失敗にする。"""
        if self._stop_generation != ticket:
            raise ProviderError("llama-server の起動はキャンセルされました。")

    def _stop_locked(self) -> bool:
        """停止を確認できたときだけ管理記録を消す。"""
        process = self.process
        # 管理対象が無ければ、外部サーバは触らない。
        if process is None:
            return True
        try:
            stopped = bool(kill_process_tree(process))
        except (OSError, subprocess.SubprocessError):
            stopped = False
        # 失敗時は記録を残し、次の eject で停止を再試行する。
        if not stopped:
            return False
        self.process = None
        self.base_url = ""
        self.model_path = ""
        # 子が終わったあとでログを閉じる。
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None
        return True


def diffusers_python(config: AppConfig) -> Path | None:
    """Diffusers Worker 用の独立 Python を返す。本体環境のものは使わない。"""
    override = os.environ.get("MODELFORGE_DIFFUSERS_PYTHON", "").strip()
    # 明示指定があれば、そのファイルだけを使う。条件外なら倒さず None。
    if override:
        path = Path(override)
        return path if is_worker_python(config, path) else None
    candidate = venv_python(engine_paths(config)["diffusers_venv"])
    return candidate if is_worker_python(config, candidate) else None


def hunyuan_python(config: AppConfig) -> Path | None:
    """Hunyuan3D Worker 用の Python を返す。指定があればそれを優先する。"""
    override = os.environ.get("MODELFORGE_HUNYUAN3D_PYTHON", "").strip()
    # 利用者の指定は、存在確認も含めて呼び出し側でそのまま使う。
    if override:
        return Path(override)
    candidate = venv_python(engine_paths(config)["hunyuan_venv"])
    return candidate if is_worker_python(config, candidate) else None


def hunyuan_root(config: AppConfig) -> str:
    """Hunyuan3D のソースの場所を返す。無ければ空。"""
    override = os.environ.get("MODELFORGE_HUNYUAN3D_ROOT", "").strip()
    if override:
        return override
    source = engine_paths(config)["hunyuan_source"]
    return str(source) if source.is_dir() else ""


def venv_python(venv_dir: Path) -> Path:
    """venv 内の Python のパスを返す。"""
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _preferred_port(base_url: str) -> int:
    """設定 URL のポートを返す。無い、または不正なら 8080。"""
    try:
        return int(urlparse(base_url).port or 8080)
    except ValueError:
        return 8080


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
        "hunyuan_venv": root / "hunyuan3d-venv",
        "hunyuan_source": root / "hunyuan3d-src",
    }
