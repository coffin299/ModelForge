# Contributing

ModelForge への変更は、モデル本体を含めない前提で受け付けます。

## 開発環境

1. Python 3.11 を用意する
2. `py -3.11 -m pip install -r requirements.txt` を実行する
3. `py -3.11 -m unittest discover -s tests -v` でテストする
4. Windows では `start.bat` で UI を起動できる。`py -3.11` で `.venv` を用意する。既存の非 3.11 `.venv` は削除せず退避し、依存が揃っていれば pip を省略する

`.venv/` はコミットしないでください。

## ブランチ運用

- 既定ブランチは `main`
- 作業は feature ブランチで行い、Pull Request を出す
- `main` への force push はしない

## コーディング規約

- Python は PEP 8 に従う
- 設定とモデル定義は YAML で管理する
- モデル定義とダウンロード処理を混ぜない

## テスト

- 単体テストは `tests/` にある
- CI ではモデル本体をダウンロードしない
- GPU 推論テストは追加しない
- 画像 / 3D / LLM の自動テストは `tests/fakes.py` の代役 Provider を使う
- 代役や mock の Provider はアプリ本体（`modelforge/`、`configs/`、UI）へ追加しない
- GPU の eject 経路は代役 Provider で確認し、実推論テストは追加しない
- Forge / ComfyUI / 学習ツール / Hunyuan3D / Blender を CI や本体環境へ強制導入しない

## Pull Request

1. 変更理由が分かる説明を書く
2. テスト結果を書く
3. モデル本体、生成物、`.env` が含まれていないことを確認する

## Issue

再現手順、期待結果、実際の結果を書いてください。秘密情報は貼らないでください。

## モデルファイルの禁止

次はコミットしないでください。

- Checkpoint、safetensors、GGUF、ONNX などのモデル本体
- LoRA、VAE、量子化済み重み
- Hugging Face キャッシュ
- 生成画像、生成メッシュ、推論結果
- API キー、トークン、`.env`

モデルを追加する場合は `configs/models/registry.yaml` に取得情報だけを書き、ライセンス未確認のまま `enabled: true` にしないでください。
