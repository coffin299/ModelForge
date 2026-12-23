<p align="center">
  <img src="https://count.getloli.com/@avatorBuild?theme=gelbooru&padding=7&offset=0&align=top&scale=1&pixelated=1&darkmode=0" alt="Moe Counter">
</p>

# ModelForge

<p align="center">
  <a href="https://github.com/coffin299/ModelForge/actions/workflows/ci.yml"><img src="https://github.com/coffin299/ModelForge/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License"></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white" alt="FastAPI"></a>
</p>

ローカルの画像生成、プロンプト用 LLM、キャラクター管理、LoRA、3D、Blender をつなぐオーケストレーションアプリです。  
モデル本体は Git に置かず、手元の Checkpoint / LoRA / GGUF をパスで指定して使います。

画像生成エンジン、LLM、Character System、LoRA 学習は分離しています。Forge、ComfyUI、Blender は外部環境へ接続します。画像と LLM は、設定画面で導入した llama-server と Diffusers Worker をこのアプリが起動して単体推論できます。

## できること

| 領域 | 内容 |
| --- | --- |
| モデル管理 | レジストリ、ライセンス確認付きダウンロード、ディレクトリ走査 |
| 画像生成 | ローカル Diffusers / Forge / ComfyUI / Cloud 土台 |
| プロンプト | Character Sheet Planner、Prompt Enhancement、Prompt Composer |
| キャラクター | Identity Lock、Profile、Reference Set、方向を指定した / 6 方向一括の複数視点生成と承認、参照画像に似せた生成 |
| LoRA | 登録、Stack、Weight、互換性警告、データセット作成、外部 Worker 学習 |
| 3D / Blender | Hunyuan3D-2mv、Stable Fast 3D、GLB プレビュー、FBX Export、再取り込み |
| 実行環境 | GPU 状態確認、低 VRAM 向けの順次ロードと使用後 eject |

Checkpoint / VAE / LLM はファイルパスで指定し、選択内容を保存します。外部 llama.cpp が無いときは、選択した GGUF で llama-server を起動します。

## 制限

- Forge / ComfyUI は自動インストールしません
- Diffusers の実推論は独立 Worker 環境で行います。本体 .venv へ torch は入れません
- LoRA 学習には `MODELFORGE_LORA_TRAINER` で指定する外部 Worker が必要です。未設定なら学習は失敗します
- クラウドの具体サービス Adapter は未接続です
- 参照画像の属性は自動確定しません
- Hunyuan3D / Stable Fast 3D は独立 Worker 環境が必要です。本体へ torch などは入れません。Hunyuan3D は設定画面から導入できます（[docs/models/README.md](docs/models/README.md)）。Stable Fast 3D の環境は自分で用意します
- Blender はユーザー所有の実行ファイルを使います
- VRM 出力と Rigging は将来拡張です

## 動作環境

| 項目 | 内容 |
| --- | --- |
| OS | Windows / Linux / macOS を想定。開発確認は Windows |
| Python | 3.11 |
| GPU | 画面や管理機能の確認だけなら不要 |
| 実画像生成 | ローカル Diffusers Worker、またはユーザー所有の Forge / ComfyUI |
| 実プロンプト強化 | ローカル llama-server とユーザー指定の GGUF。既存サーバがあればそちらを使います |

低 VRAM 時は `eject_after_use` により、LLM → 画像 → 3D を同時常駐させません。Eject に失敗した場合は次のモデルを載せず、停止します。サーバ未起動や Forge 生成失敗など、モデルが実際に載っていない場合は停止しません。本当にロード済みで解放を確認できない場合は停止します。キャンセルは Worker 停止後に GPU ロックを返し、止まっていないときは `cancelled` と申告しません。二重キャンセルでも後始末は最後まで行い、完了済みジョブの状態は上書きしません。
未確認の CPU / RAM / 実モデル要件は断定しません。

## セットアップ

Python 3.11 を用意します。Windows の `start.bat` は `.venv` が無ければ `py -3.11` で作成します。3.11 以外の既存 `.venv` は削除せず退避します。依存が揃っていれば pip は実行しません。`.venv/` は Git 管理しません。

手動で入れる場合:

```bat
py -3.11 -m pip install -r requirements.txt
```

本体環境へ torch や学習用ライブラリは入れないでください。ローカル推論エンジンは設定画面から同意後に `runtime/engines` へ導入します。3D 生成に使う Hunyuan3D の実行環境も、設定画面の「3D 生成エンジン」から同意後に導入できます（NVIDIA GPU が必要）。

## 起動

Windows では `start.bat` を使えます。中身は英語です。Python 3.11 だけを使い、`.venv` が無いときは作成します。`.venv` が 3.11 以外なら削除せずリネームして退避します。依存が満たされていればネットワーク経由の pip は行いません。

```bat
start.bat
py -3.11 -m modelforge serve
```

サーバが待ち受けを始めると、既定のブラウザで [http://127.0.0.1:8765](http://127.0.0.1:8765) を自動で開きます。開きたくない場合は `start.bat --no-browser`（または `serve --no-browser`）を使います。初期 Provider は画像が `diffusers`、3D が `hunyuan3d-2mv` です。画像を生成するには、設定画面でローカル推論エンジンを導入して Checkpoint を指定するか、Forge / ComfyUI を起動してください。テスト用の mock は廃止しました。`.env` や YAML に残った `mock` は既定の Provider に置き換えます。

- 既定の待ち受けは `127.0.0.1` のローカル専用です
- `--host 0.0.0.0` などループバック以外では `MODELFORGE_API_TOKEN` が必要です
- 外部 bind 時は、このマシンの LAN IP やホスト名からの Host を許可します。`evil.example` のような別名 Host は拒否します
- 追加で許可する Host は `MODELFORGE_ALLOWED_HOSTS` にカンマ区切りで書けます
- トークン設定時は `/api/` と `/docs` に認証が必要です

初回起動時は環境設定画面が開き、`HF_TOKEN` などを GUI から保存できます。続けてモデルダウンロード画面が開きます。ライセンス確認後に取得するか、あとで設定画面から取得できます。同意なしの自動ダウンロードはしません。Stable Fast 3D など gated モデルは、`HF_TOKEN` を設定したうえで、同じ Hugging Face アカウントでモデルページの利用条件へ同意する必要があります。トークンがあるだけではアクセス権は付きません。秘密値は画面へ再表示しません。環境変数の保存は画面の CSRF か API トークンが必要です。`MODELFORGE_API_TOKEN` は保存後すぐに認証へ反映し、消去には現在のトークンが必要です。URL の認証情報、クエリの値、`#` 以降は応答で伏せます。画面が伏せた URL をそのまま再保存すると、既存の値を残します。伏せ字（`***`）を残したまま書き換えた URL と、不正なポートの URL は保存しません。

モデル取得 CLI:

```bat
py -3.11 -m modelforge list
py -3.11 -m modelforge info hunyuan3d-2mv
```

## 使い方の要点

- 画像生成はジョブとして開始し、実行中にキャンセルできます
- Checkpoint / VAE / LLM は一覧選択かパス入力で指定し、次回起動時に復元します
- 画像は 1 枚の立ち絵として生成します。画面の固定プロンプトは、プロンプトを強化しても消えず、毎回の生成に付きます。LLM が `character sheet` や `model sheet` などを足した場合は取り除きます
- キャラの特徴は日本語などで書けます。「プロンプトを強化」を実行すると、追加の指示と Identity Lock を英語に翻訳し、出力は常に英語になります。強化せずに生成した場合は翻訳しません
- ローカル Diffusers の Checkpoint は SD 1.5 / SDXL の単一ファイル（`.safetensors` / `.ckpt`）です。アプリには含まれないため、利用者が用意して `models` に置きます。Stable Fast 3D などの 3D モデルは一覧に出さず、指定しても理由を示して断ります
- このアプリが起動する llama-server のコンテキスト長は `configs/default.yaml` の `llm.context_size`（既定 16384、0 はモデル最大長）です。大きすぎると VRAM が溢れて生成が極端に遅くなります。応答待ちの上限は `llm.timeout_seconds`（既定 300 秒）です
- 設定画面でローカル推論エンジンを導入すると、Forge や外部 llama.cpp が無くても Diffusers 画像生成と GGUF の LLM 推論ができます
- エンジンの取得は GitHub の許可ホストだけを使い、SHA-256 とサイズが一致した llama.cpp だけを展開します。pip は推移的依存まで版と SHA-256 を固定した配布物だけを PyPI（GPU 版 torch は download.pytorch.org）から入れ、`PIP_*` 環境変数と pip 設定ファイルは使いません。社内ミラーは使えません。プロキシと CA の環境変数は引き継ぎ、実際の経路を同意欄に表示します
- エンジン導入はキャンセルでき、2 時間で打ち切ります。失敗やキャンセル時は元の llama.cpp と Diffusers 環境へ戻します。ただし llama.cpp の更新後に Diffusers が失敗した場合、llama.cpp は更新されたままになり、エラーでそう知らせます
- Diffusers の導入確認と Worker は隔離実行（`-I`）します。`PYTHONPATH` や user site に入れたパッケージは使いません
- 外部の LLM サーバは、`/models` が指定モデル（GGUF 名または `llm.model_name`）を返す場合だけ使います
- `MODELFORGE_DIFFUSERS_PYTHON` で指定した環境は変更しません。`MODELFORGE_LLAMA_SERVER` は `llama-server` という名前の実行ファイルだけを受け付けます
- llama-server を停止できない、または Diffusers の生成が実行中のときは Eject 成功にせず、次のモデルを載せません
- Diffusers の入力は幅と高さ 64〜2048（8 の倍数）、steps 1〜150、CFG 0〜30、LoRA 8 個までです
- 複数視点は、方向ボタン（正面・斜め前・左側面・右側面・背面・顔アップ）で 1 枚ずつ、または「全部生成」でまとめて作ります。向きの指定はプロンプトの先頭に入ります
- 右側面は、左右が同じ向きになりやすいので、左側面を左右反転して作ります（チェックを外すと向きの指定で生成します）
- 「参照画像に似せる」は IP-Adapter を使い、正面の参照画像（方向の枠に画像があればそれ）に似せます。ローカル Diffusers と参照用モデル（約 3.5 GB、画面から同意して取得）が必要です。見た目の一致は保証しません
- 解像度の既定は立ち絵向けの 832 × 1216 です
- 3D 入力には承認済み画像だけを使います
- 画像生成画面の右側に生成アセットが並びます。参照画像の枠へドラッグすると、その方向の承認済み参照になり、3D 生成の入力に入ります。同じ方向の以前の参照は承認が外れ、枠の × でも外せます（画像は削除しません）。キャラクター未選択なら名前を入力して作成します
- 3D キャラクタープレビューは 3D 生成画面にあります
- 生成アセットは「一覧から除外」で隠せます（「除外した画像を表示」から戻せます）。「画像を削除」は確認のうえ画像ファイルを消し、その画像を使う参照も外します。元に戻せません
- Blender が無い環境では、正常な `.blend` も再取り込みと Export 検証を常時拒否します
- LoRA 管理から学習の開始とキャンセルができます
- 実測できる環境では、空き VRAM が `required_free_mb` 未満だと開始しません
- モデル取得、画像 / 3D 生成、学習の進行状況は画面のプログレスバーで確認できます

画面項目の日英説明は [docs/UI_GUIDE.md](docs/UI_GUIDE.md) にあります。

## 保存先

モデル本体、LoRA、生成画像、学習データは GitHub に含まれません。

| 種類 | 既定パス |
| --- | --- |
| Checkpoint | `./models` |
| LoRA | `./loras` |
| LLM | `./llm` |
| 生成画像 | `./generated` |
| キャラクター | `./data/characters` |

保存先は `configs/default.yaml` と環境変数で変更できます。選択中のモデルパスは `runtime/ui_prefs.json` に保存します。削除済みの保存パスは空へ戻し、保存失敗は UI に理由を出します。

## ドキュメント

- [モデル取得ガイド](docs/models/README.md)
- [画像生成の設計](docs/IMAGE_GENERATION_DESIGN.md)
- [3D 生成と Blender 連携](docs/THREED_GENERATION_DESIGN.md)
- [UI ガイド](docs/UI_GUIDE.md)
- [変更履歴](CHANGELOG.md)
- [開発手順](CONTRIBUTING.md)

## ディレクトリ構成

```text
ModelForge/
  configs/                 保存先、モデル定義、Provider、System Prompt
  docs/                    設計とモデル取得手順
  modelforge/              ダウンロード、画像生成、3D、Blender、API、UI
  tests/                   単体テスト。実モデルの代役はここだけに置く
  models/ loras/ llm/      ユーザーのモデル。Git 管理対象外
  generated/ data/         生成物とキャラクターデータ。Git 管理対象外
```

## 開発

```bat
py -3.11 -m unittest discover -s tests -t . -v
py -3.11 scripts/check_repo_safety.py
```

`check_repo_safety.py` は、追跡中の秘密ファイル、実トークン、モデル本体、大きすぎるバイナリを検出します。識別子の `hf_` は対象にしません。  
CI では実 Checkpoint、実 LoRA、実 LLM を使いません。

## ライセンス

ModelForge 本体は [Apache License 2.0](LICENSE) です。  
外部モデル、LoRA、LLM のライセンスは本体ライセンスと別です。
