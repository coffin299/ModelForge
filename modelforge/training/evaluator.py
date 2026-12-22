"""学習後の評価。自動スコアだけで採用を決めない。"""

from __future__ import annotations

from typing import Any


class TrainingEvaluator:
    """テスト生成結果をユーザー判断用にまとめる。"""

    def summarize(
        self,
        lora_id: str,
        sample_images: list[str],
    ) -> dict[str, Any]:
        return {
            "lora_id": lora_id,
            "sample_images": sample_images,
            "auto_score": None,
            "decision_required": True,
            "notes": [
                "自動評価だけで LoRA 品質を断定しません。",
                "採用する場合は Character Profile へ紐付けてください。",
            ],
        }
