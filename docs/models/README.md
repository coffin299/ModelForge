# モデル取得ガイド

ModelForge はモデル本体を GitHub に置きません。取得先、保存先、ライセンスだけをリポジトリで管理します。

モデル本体は自動ダウンロードしません。取得前にライセンス確認が必要です。

UI では初回起動時、または設定画面の「モデルをダウンロード」から取得できます。CLI と同じく、ライセンス同意と disabled モデルの明示許可が必要です。

## Hunyuan3D-2mv

- モデル名: Hunyuan3D-2mv
- 用途: 多視点画像からの 3D 形状生成
- 公式 Hugging Face: https://huggingface.co/tencent/Hunyuan3D-2mv
- 公式 GitHub: https://github.com/Tencent-Hunyuan/Hunyuan3D-2
- 既定バリアント: `hunyuan3d-dit-v2-mv`
- 保存先:
  - `models/hunyuan3d-2mv/hunyuan3d-dit-v2-mv/config.yaml`
  - `models/hunyuan3d-2mv/hunyuan3d-dit-v2-mv/model.fp16.safetensors`
- 容量: safetensors は 4,928,151,562 bytes
- 必要環境: 公式 README では形状生成に 6 GB VRAM。RAM は未確認
- ライセンス: Tencent Hunyuan 3D 2.0 Community License Agreement
  - https://huggingface.co/tencent/Hunyuan3D-2/blob/main/LICENSE
  - EU / UK / 韓国ではライセンスが適用されない
  - 商用利用は条件付き。月間アクティブユーザー 100 万超は別許諾
  - 再配布は条件付き
  - 出力を他モデルの学習に使ってはならない

### ダウンロード方法

1. 依存関係を入れる
2. ライセンスを確認する
3. 明示フラグ付きで取得する

```bat
py -3.11 -m pip install -r requirements.txt
py -3.11 -m modelforge info hunyuan3d-2mv
py -3.11 -m modelforge download hunyuan3d-2mv --accept-license --allow-disabled
```

認証が必要なモデルでは、環境変数 `HF_TOKEN` または `HUGGINGFACE_HUB_TOKEN` を使います。初回起動画面と設定画面から GUI 保存できます。トークンをソースや registry に書かないでください。

### Hunyuan3D の実行環境（Windows / NVIDIA GPU）

モデルの取得だけでは 3D 生成できません。公式ソースと専用の Python 環境が必要です。ModelForge は自動で作らないので、手動で用意します（PowerShell）。場所はアプリのフォルダ外なら任意です。

```powershell
git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git "$HOME\Hunyuan3D-2"
py -3.11 -m venv "$HOME\Hunyuan3D-2\.venv"
$py = "$HOME\Hunyuan3D-2\.venv\Scripts\python.exe"
& $py -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
& $py -m pip install diffusers==0.32.2 transformers==4.48.3 accelerate einops omegaconf tqdm numpy pillow pyyaml safetensors huggingface_hub opencv-python scikit-image trimesh pymeshlab
& $py -B -c "import sys; sys.path.insert(0, r'$HOME\Hunyuan3D-2'); from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline; print('OK')"
```

最後に `OK` と出たら、設定画面で次の 2 つを保存します。

| 項目 | 値 |
| --- | --- |
| Hunyuan3D Python | `C:\Users\<ユーザー名>\Hunyuan3D-2\.venv\Scripts\python.exe` |
| Hunyuan3D Root | `C:\Users\<ユーザー名>\Hunyuan3D-2` |

- 上の依存は形状生成に必要な分だけです。公式の `requirements.txt` にあるテクスチャ生成やデモ用の依存は入れません
- 背景は除去しません。参照画像は白か無地の背景にします
- この手順の実機確認はしていません

### 注意事項

- `.ckpt` は pickle を含むため、既定取得対象にしていません
- `fast` / `turbo` バリアントは registry に記録していますが、既定ダウンロード対象外です
- テクスチャ生成用の Paint モデルは別リポジトリであり、今回の仮登録には含めていません
- ダウンロードしたファイルは Git 管理対象外です
- 推論は独立 Worker 環境で行います。本体の Python 環境へ hy3dgen を入れないでください

## IP-Adapter

- モデル名: IP-Adapter
- 用途: 参照画像に似せた画像生成（ローカル Diffusers のみ）。取得しなくても、プロンプトだけの生成は使える
- 公式 Hugging Face: https://huggingface.co/h94/IP-Adapter
- 公式 GitHub: https://github.com/tencent-ailab/IP-Adapter
- 保存先:
  - `models/ip-adapter/sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors`（SDXL 用）
  - `models/ip-adapter/models/ip-adapter-plus_sd15.safetensors`（SD 1.5 用）
  - `models/ip-adapter/models/image_encoder/config.json`
  - `models/ip-adapter/models/image_encoder/model.safetensors`
- 容量: 合計 約 3.5 GB
- 必要環境: 参照画像を使わない生成より VRAM を多く使う。必要量は未確認
- ライセンス: Apache License 2.0
  - https://www.apache.org/licenses/LICENSE-2.0

```bat
py -3.11 -m modelforge info ip-adapter
py -3.11 -m modelforge download ip-adapter --accept-license
```

## Stable Fast 3D

- モデル名: Stable Fast 3D
- 用途: 単一画像からの補助 3D 再構成。マルチビュー生成の代替ではない
- 公式 Hugging Face: https://huggingface.co/stabilityai/stable-fast-3d
- 公式 GitHub: https://github.com/Stability-AI/stable-fast-3d
- 保存先:
  - `models/stable-fast-3d/config.yaml`
  - `models/stable-fast-3d/model.safetensors`
- 容量: safetensors は 4,024,289,892 bytes
- チェックサム: 公式 LFS 値が未確認のため未登録
- 必要環境: 公式 README では単一画像入力で約 6 GB VRAM。RAM は未確認
- ライセンス: Stability AI Community License
  - https://stability.ai/license
  - 年商 100 万米ドル以上の商用利用は Enterprise License が必要
  - Hugging Face 上で gated
  - 取得前に https://huggingface.co/stabilityai/stable-fast-3d で利用条件へ同意する
  - `HF_TOKEN` または `HUGGINGFACE_HUB_TOKEN` を設定する
  - トークンが有効でも、同じアカウントが authorized list に入っていないと 403 になる

```bat
py -3.11 -m modelforge info stable-fast-3d
py -3.11 -m modelforge download stable-fast-3d --accept-license --allow-disabled
```
