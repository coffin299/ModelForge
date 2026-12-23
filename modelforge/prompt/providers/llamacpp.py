"""llama.cpp の OpenAI 互換 API へ接続する。"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from modelforge.config import load_config
from modelforge.engines.llama_runtime import (
    get_llama_runtime,
    is_models_response,
    llm_auth_headers,
    match_model_id,
    served_model_ids,
)
from modelforge.errors import ProviderError
from modelforge.prompt.providers.base import PromptEnhancementProvider
from modelforge.urlmask import mask_url_credentials, redact_text


class LlamaCppPromptProvider(PromptEnhancementProvider):
    """ローカル OpenAI 互換 API を使う。Qwen を画像生成には使わない。"""

    provider_id = "llama_cpp"

    def __init__(
        self,
        base_url: str,
        model_name: str,
        timeout_seconds: int = 120,
        model_path: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds
        self.model_path = model_path
        self.loaded = False
        # 実際にロードを試みたかどうか。未接続工場インスタンスと区別する。
        self._was_loaded = False
        # 自分が起動したサーバを止めたかどうか。
        self._managed = False
        # 接続先が実際に返したモデル ID。推論と unload の指定に使う。
        self._served_id: str | None = None

    def _headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json", **llm_auth_headers()}

    def inspect_model_file(self) -> dict[str, Any]:
        """指定パスの GGUF 有無だけ確認する。MTP 対応は未検証なら unknown。"""
        if not self.model_path:
            return {"model_path": None, "exists": False, "architecture": "unknown"}
        path = Path(self.model_path)
        return {
            "model_path": str(path),
            "exists": path.is_file(),
            "suffix": path.suffix.lower(),
            "architecture": "unknown",
            "mtp_supported": "unknown",
        }

    async def get_status(self) -> dict[str, Any]:
        runtime = get_llama_runtime()
        if runtime.is_running() and runtime.base_url:
            self.base_url = runtime.base_url
        try:
            response = await asyncio.to_thread(
                requests.get,
                f"{self.base_url}/models",
                headers=self._headers(),
                timeout=min(self.timeout_seconds, 3),
            )
            # 404 など別サービスの応答は、LLM サーバとみなさない。
            server_running = is_models_response(response)
        except requests.RequestException:
            response = None
            server_running = False
        model_served = server_running and self._serves_model(runtime, response)
        config = load_config()
        model = self.inspect_model_file()
        can_start = bool(
            model.get("exists")
            and runtime.discover_executable(config) is not None
        )
        # サーバ未起動でも、GGUF と llama-server があればローカル推論できる。
        # 別モデルを載せたサーバが動いている場合は、使えるとみなさない。
        available = model_served if server_running else can_start
        status = {
            "provider_id": self.provider_id,
            "available": available,
            "server_running": server_running,
            "model_served": model_served,
            "managed_ready": can_start,
            # サーバが落ちたり別モデルになったら、ロード済みと申告しない。
            "loaded": self.loaded and model_served,
            "model": model,
        }
        # 画面とエラーで理由が分かるようにする。
        if server_running and not model_served:
            status["detail"] = (
                f"接続先の LLM サーバは指定モデル「{self.model_name}」を提供していません。"
            )
        return status

    def _serves_model(self, runtime: Any, response: Any) -> bool:
        """接続先が指定モデルを持つかを返す。自分で起動したサーバは起動内容で判断する。"""
        if runtime.is_running() and runtime.base_url == self.base_url:
            self._served_id = None
            # パス未指定なら、起動済みの管理サーバをそのまま使う。
            if not self.model_path:
                return True
            return runtime.model_path == str(Path(self.model_path).resolve())
        self._served_id = match_model_id(served_model_ids(response), self.model_name)
        return self._served_id is not None

    async def load_model(self, config: dict[str, Any]) -> dict[str, Any]:
        runtime = get_llama_runtime()
        app_config = load_config()
        preferred = self.base_url
        # 再ロードが途中で失敗しても、前回のロード済み表示を残さない。
        self.loaded = False
        # この時点より後の停止要求があれば、起動を中止させる。
        ticket = runtime.start_ticket()
        reachable = await asyncio.to_thread(runtime.server_reachable, preferred)
        # 管理中サーバ、未起動、モデル差し替えを ensure_started 側で扱う。
        if runtime.has_managed_process() or not reachable:
            try:
                started = await asyncio.to_thread(
                    runtime.ensure_started,
                    app_config,
                    self.model_path,
                    preferred,
                    ticket,
                )
            except asyncio.CancelledError:
                # スレッドは止まらないので、起動待ちへ中止を伝える。
                runtime.request_stop()
                raise
            self.base_url = started
            # 自分が起動したときだけ、eject でプロセスを止める。
            self._managed = runtime.is_running() and runtime.base_url == started
        else:
            # 先に動いている外部サーバは止めない。
            self._managed = False
        status = await self.get_status()
        if not status.get("server_running"):
            raise ProviderError("llama.cpp サーバに接続できません。")
        # モデル無し・別モデル・型不正の応答は、ロード済みと申告しない。
        if not status.get("model_served"):
            raise ProviderError(
                str(status.get("detail"))
                + " llm.model_name か GGUF のファイル名を接続先と合わせてください。"
            )
        self.loaded = True
        self._was_loaded = True
        # 状態はロード前に作ったので、結果を反映する。
        status["loaded"] = True
        return status

    async def unload_model(self) -> dict[str, Any]:
        """llama.cpp 側へ unload を依頼する。ユーザーのサーバプロセスは止めない。"""
        # まずローカルのロード状態を落とす。
        self.loaded = False
        runtime = get_llama_runtime()
        # 管理サーバは全インスタンス共有。起動した本人でなくても停止を再試行する。
        had_managed = runtime.has_managed_process() or self._managed
        stopped = await asyncio.to_thread(runtime.stop)
        if not stopped:
            # 記録は消さない。次の eject で同じプロセスの停止をやり直す。
            return {
                "provider_id": self.provider_id,
                "loaded": False,
                "ejected": False,
                "unload_kind": "managed_process",
                "warning": "llama-server を停止できず、VRAM に残っている可能性があります。",
            }
        if had_managed and (self._managed or not self._was_loaded):
            self._managed = False
            self._was_loaded = False
            return {
                "provider_id": self.provider_id,
                "loaded": False,
                "ejected": True,
                "unload_kind": "managed_process",
            }
        # 一度も載せていなければ、VRAM 減少確認の対象にしない。
        if not self._was_loaded:
            return {
                "provider_id": self.provider_id,
                "loaded": False,
                "ejected": True,
                "not_loaded": True,
                "unload_kind": "not_loaded",
                "detail": "llama.cpp は未ロードのため常駐なしとして扱います。",
            }
        warnings: list[str] = []
        # サーバが落ちているなら、こちらが保持している VRAM は無い。
        try:
            probe = await asyncio.to_thread(
                requests.get,
                f"{self.base_url}/models",
                headers=self._headers(),
                timeout=2,
            )
            reachable = probe.status_code < 500
        except requests.RequestException:
            reachable = False
        if not reachable:
            # 載せた外部サーバに届かなければ、解放を確認できない。
            return {
                "provider_id": self.provider_id,
                "loaded": False,
                "ejected": False,
                "warning": "llama.cpp サーバに接続できず、VRAM 解放を確認できません。",
            }
        # ユーザー指定の unload URL があれば最優先する。
        custom_url = os.environ.get("MODELFORGE_LLM_UNLOAD_URL", "").strip()
        # OpenAI 互換 URL からサーバ原点を求める。
        parsed = urlparse(self.base_url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        candidates = []
        if custom_url:
            candidates.append(custom_url)
        # 新しい llama.cpp router と llama-swap 系の候補。
        candidates.extend(
            [
                f"{origin}/models/unload",
                f"{origin}/unload",
            ]
        )
        for url in candidates:
            try:
                response = await asyncio.to_thread(
                    requests.post,
                    url,
                    headers=self._headers(),
                    json={"model": self._served_id or self.model_name},
                    timeout=3,
                )
                # 成功応答なら VRAM 解放を依頼できたとみなす。
                if response.status_code < 400:
                    # 解放依頼が通ったので、次回は未ロードとして扱う。
                    self._was_loaded = False
                    return {
                        "provider_id": self.provider_id,
                        "loaded": False,
                        "ejected": True,
                        "endpoint": mask_url_credentials(url),
                    }
                warnings.append(redact_text(f"{url} -> HTTP {response.status_code}"))
            except requests.RequestException as exc:
                warnings.append(redact_text(f"{url} -> {exc}"))
        # unload API が無い場合、モデルはサーバ側に残る。成功したふりはしない。
        return {
            "provider_id": self.provider_id,
            "loaded": False,
            "ejected": False,
            "warning": (
                "llama.cpp の unload API を確認できませんでした。"
                " サーバがモデルを保持したままの可能性があります。"
            ),
            "attempts": warnings,
        }

    async def enhance(self, request: dict[str, Any]) -> str:
        payload = {
            "model": self._served_id or self.model_name,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": request["system_prompt"]},
                {"role": "user", "content": request["user_prompt"]},
            ],
        }
        try:
            response = await asyncio.to_thread(
                requests.post,
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            data = response.json()
            return str(data["choices"][0]["message"]["content"])
        except requests.Timeout as exc:
            raise ProviderError(
                "LLM プロンプトエンハンスに失敗しました。"
                f"{self.timeout_seconds} 秒以内に応答がありません。"
                " llm.context_size を小さくするか llm.timeout_seconds を延ばしてください。"
            ) from exc
        except requests.HTTPError as exc:
            # コンテキスト超過などの理由はサーバの本文にあるので、伏せ字にして添える。
            body = redact_text(str(exc.response.text or "")[:300])
            raise ProviderError(
                "LLM プロンプトエンハンスに失敗しました。"
                f"HTTP {exc.response.status_code}: {body}"
            ) from exc
        except (requests.RequestException, KeyError, IndexError, TypeError) as exc:
            raise ProviderError("LLM プロンプトエンハンスに失敗しました。") from exc
