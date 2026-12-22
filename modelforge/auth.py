"""認証情報の取得。値そのものはログへ出さない。"""

from __future__ import annotations

import os


def get_hf_token() -> str | None:
    """Hugging Face トークンを環境変数から読む。"""
    # 公式でよく使われる 2 つの変数を順に見る。
    for name in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        value = os.environ.get(name, "").strip()
        # 空でなければ最初に見つかった値を返す。
        if value:
            return value
    return None


def redact_secret(value: str | None) -> str:
    """ログ用に秘密値を伏せる。"""
    # 未設定なら未設定とだけ示す。
    if not value:
        return "<unset>"
    # 値の一部も出さず、設定済みであることだけ伝える。
    return "<redacted>"
