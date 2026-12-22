"""固定 System Prompt の読込。ユーザー入力では上書きしない。"""

from __future__ import annotations

from pathlib import Path

from modelforge.errors import PromptError


class SystemPromptManager:
    """バージョン付き System Prompt を返す。"""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> str:
        if not self.path.is_file():
            raise PromptError(f"System Prompt が見つかりません: {self.path}")
        text = self.path.read_text(encoding="utf-8").strip()
        if not text:
            raise PromptError("System Prompt が空です。")
        return text
