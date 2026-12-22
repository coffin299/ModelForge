"""将来の Rigging / VRM 拡張境界。今回は処理を実行しない。"""


def describe_future_support() -> dict[str, object]:
    """未実装であることを明示する。"""
    return {
        "rigging": False,
        "vrm": False,
        "notes": [
            "Rigging と VRM は別フェーズです。",
            "自動リトポロジーや自動ウェイトは品質を保証しません。",
        ],
    }
