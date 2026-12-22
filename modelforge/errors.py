"""ModelForge 共通の例外定義。"""


class ModelForgeError(Exception):
    """ModelForge 処理全般の基底例外。"""


class ConfigError(ModelForgeError):
    """設定ファイルの読込または内容が不正なときに送出する。"""


class RegistryError(ModelForgeError):
    """モデルレジストリの読込または内容が不正なときに送出する。"""


class LicenseGateError(ModelForgeError):
    """ライセンス条件を満たさず取得を拒否したときに送出する。"""


class DownloadError(ModelForgeError):
    """ダウンロード処理が失敗したときに送出する。"""


class VerificationError(ModelForgeError):
    """取得ファイルのサイズまたはハッシュ検証に失敗したときに送出する。"""


class ProviderError(ModelForgeError):
    """画像生成または LLM Provider の接続・実行に失敗したときに送出する。"""


class JobError(ModelForgeError):
    """ジョブ作成、実行、キャンセルに失敗したときに送出する。"""


class PromptError(ModelForgeError):
    """プロンプトエンハンスまたは検証に失敗したときに送出する。"""


class StorageError(ModelForgeError):
    """保存先やファイル操作が安全でないときに送出する。"""


class GpuError(ModelForgeError):
    """GPU リソース不足または排他制御で処理を開始できないときに送出する。"""


class TrainingError(ModelForgeError):
    """LoRA 学習ジョブが失敗したときに送出する。"""


class ThreeDError(ModelForgeError):
    """3D 生成、入力検証、Export に失敗したときに送出する。"""


class BlenderError(ModelForgeError):
    """Blender の検出、起動、再取り込みに失敗したときに送出する。"""
