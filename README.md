![Moe Counter](https://count.getloli.com/@avatorBuild?theme=gelbooru&padding=7&offset=0&align=top&scale=1&pixelated=1&darkmode=0)

# ModelForge

[![CI](https://github.com/coffin299/ModelForge/actions/workflows/ci.yml/badge.svg)](https://github.com/coffin299/ModelForge/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)

ModelForge は、AI モデル本体を Git に置かず、ユーザーが所有する生成モデル・LoRA・LLM を統合管理するオーケストレーションシステムです。

Stable Diffusion 自体の再実装ではありません。画像生成エンジン、プロンプト用 LLM、Character System、LoRA 学習は分離しています。

## 主な機能

実装済み:

- モデルレジストリとライセンス確認付きダウンロード
- 画像生成 Provider（mock / Forge / ComfyUI / Diffusers Worker / Cloud 土台）
- Checkpoint やモデルディレクトリのスキャン
- Qwen 系ローカル LLM 向け llama.cpp OpenAI 互換接続
- Character Sheet Planner 用の固定 System Prompt、Prompt Enhancement、Prompt Composer
- Identity Lock、Character Profile、Reference Set
- LoRA 登録、Stack、Weight、互換性警告
- 学習データセット作成と mock / 外部 Worker による LoRA 学習ジョブ
- 複数アングルの順次生成と承認
- GPU 状態確認と実行モード
- 低 VRAM 向けの順次ロードと使用後 eject。Eject 失敗時は次モデルを載せない
- 画像生成 UI と REST API
- 初回起動時または手動のモデルダウンロード画面
- 3D 生成 Provider（mock / Hunyuan3D-2mv / Stable Fast 3D）
- Reference Set からの方向別入力処理
- GLB プレビュー、FBX Export、Blender 起動と再取り込み

制限:

- Forge / ComfyUI はユーザーが別途起動した URL に接続します。自動インストールしません
- Diffusers 実推論と本格 LoRA 学習は独立 Worker / 外部ツールが必要です
- クラウドの具体サービス Adapter は未接続です
- 参照画像の自動属性解析は未接続で、属性を勝手に確定しません
- Hunyuan3D / Stable Fast 3D は独立 Worker 環境が必要です。本体環境へ torch 等を入れません
- Blender はユーザー所有の実行ファイルを使います。自動インストールしません
- VRM 出力と Rigging は将来拡張です

## 動作環境

- OS: Windows / Linux / macOS を想定。開発確認は Windows
- Python: 3.11 が必要
- 画像生成 UI の Mock 動作に GPU は不要
- 低 VRAM 時は `eject_after_use` により、LLM → 画像 → 3D を同時常駐させない
- 実生成にはユーザー所有の Forge、ComfyUI、または Diffusers Worker が必要
- プロンプトエンハンスの実運用には llama.cpp 互換サーバとユーザー指定の GGUF が必要
- 画像モデルと LLM はファイルパスで指定し、選択内容を保存する。LLM の実ロードは起動済み llama.cpp が行う

未確認の CPU / RAM / 実モデル要件は断定しません。

## インストール

```bat
py -3.11 -m pip install -r requirements.txt
```

仮想環境を使う場合は各自で作成してください。`.venv/` は Git 管理しません。

本体環境へ torch や学習用ライブラリを入れないでください。

## 起動

Windows では `start.bat` を実行できます。中身は英語です。Python 3.11 だけを使います。`.venv\Scripts\python.exe` があればそれが 3.11 のときだけ起動します。なければインストール済みの Python 3.11 を探し、依存パッケージが入っている interpreter を優先します。仮想環境は自動作成しません。

```bat
start.bat
py -3.11 -m modelforge serve
```

ブラウザで `http://127.0.0.1:8765` を開きます。初期 Provider は `mock` です。

既定の `127.0.0.1` 待ち受けはローカル専用です。トークン未設定のまま外部へ公開しません。`--host 0.0.0.0` のようにループバック以外で待ち受ける場合は、環境変数 `MODELFORGE_API_TOKEN` が必要です。トークンを設定すると `/api/` と `/docs` は認証必須になります。

画像生成 UI は `/api/image/jobs` でジョブを開始し、生成中にキャンセルできます。Checkpoint / VAE / LLM はファイルパスで指定し、選択内容を保存します。複数視点は承認後に同じセッションで次方向を生成します。学習は LoRA 管理から Mock 開始とキャンセルができます。実測できる環境では空き VRAM が `required_free_mb` 未満だと開始しません。

初回起動時はモデルダウンロード画面が開きます。ライセンス確認後に取得するか、あとで設定画面から取得できます。同意なしの自動ダウンロードはしません。

モデル取得 CLI は従来どおり使えます。

```bat
py -3.11 -m modelforge list
py -3.11 -m modelforge info hunyuan3d-2mv
```

## モデルと生成物の配置

モデル本体、LoRA、生成画像、学習データは GitHub に含まれません。

- Checkpoint: `./models`
- LoRA: `./loras`
- LLM: `./llm`
- 生成画像: `./generated`
- キャラクター: `./data/characters`

保存先は `configs/default.yaml` と環境変数で変更できます。

仮登録 3D モデルの詳細は [docs/models/README.md](docs/models/README.md) を参照してください。

画像生成の設計は [docs/IMAGE_GENERATION_DESIGN.md](docs/IMAGE_GENERATION_DESIGN.md) を参照してください。

3D 生成と Blender 連携は [docs/THREED_GENERATION_DESIGN.md](docs/THREED_GENERATION_DESIGN.md) を参照してください。

UI 各項目の日本語 / 英語説明は [docs/UI_GUIDE.md](docs/UI_GUIDE.md) を参照してください。

## ディレクトリ構成

```text
ModelForge/
  configs/                 保存先、モデル定義、Provider、System Prompt
  docs/                    設計とモデル取得手順
  modelforge/              ダウンロード、画像生成、3D、Blender、API、UI
  tests/                   Mock 中心の単体テスト
  models/ loras/ llm/      ユーザーのモデル。Git 管理対象外
  generated/ data/         生成物とキャラクターデータ。Git 管理対象外
```

## 開発

```bat
py -3.11 -m unittest discover -s tests -v
py -3.11 scripts/check_repo_safety.py
```

`check_repo_safety.py` は追跡中の秘密ファイル、実トークン、モデル本体、大きすぎるバイナリを検出します。識別子の `hf_` は対象にしません。

CI では実 Checkpoint、実 LoRA、実 LLM を使いません。

## ライセンス

ModelForge 本体は [Apache License 2.0](LICENSE) です。

外部モデル、LoRA、LLM のライセンスは本体ライセンスと別です。
