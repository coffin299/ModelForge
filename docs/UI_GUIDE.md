# UI Guide / UI ガイド

ModelForge UI の各項目について、日本語と英語の説明です。
This guide describes each ModelForge UI item in Japanese and English.

画面は明るい背景、紫のアクセント、左サイドバー、上部タブで構成します。

## Launch / 起動

| Item / 項目 | 日本語 | English |
| --- | --- | --- |
| start.bat | Windows 用の起動バッチです。Python 3.11 以降が必要で、`.venv` があればそこから起動します。 | Windows launcher. Requires Python 3.11 or newer and uses `.venv` when present. |

## Navigation / 画面移動

| Item / 項目 | 日本語 | English |
| --- | --- | --- |
| キャラクター制作 | キャラクター作成と Identity Lock を行います。 | Creates a character and saves Identity Lock. |
| 画像生成 | 参照画像、モデル、プロンプト、LoRA を指定して画像を生成します。 | Generates images from references, model settings, prompts, and LoRA. |
| 3D生成 | 方向別画像から 3D メッシュを作ります。 | Builds a 3D mesh from per-view images. |
| Blender編集 / Blender連携 | 外部 Blender で開き、編集結果を再取り込みます。 | Opens external Blender and reimports edits. |
| 最終出力 | FBX / GLB を出力します。 | Exports FBX or GLB. |
| LoRA管理 | LoRA の登録とスキャンを行います。 | Registers and scans LoRA files. |
| 設定 | GPU、eject、モデルダウンロードを扱います。 | Manages GPU, eject, and model downloads. |
| ログ | プロンプトとジョブ履歴を表示します。 | Shows prompt and job history. |
| ヘルプ | 接続方針と制限を表示します。 | Shows connection rules and limits. |

## GPU / VRAM

| Item / 項目 | 日本語 | English |
| --- | --- | --- |
| GPU状況 / GPU status | 使用率と VRAM 使用量を表示します。 | Shows utilization and VRAM usage. |
| GPU状態を更新 | GPU 状態を再取得します。 | Reloads GPU status. |
| モデルを VRAM から外す | LLM、画像、3D のモデルを外します。外部プロセスは止めません。 | Unloads LLM, image, and 3D models. External processes are not stopped. |
| 使用後にモデルを外す | 各処理のあとで eject し、次のモデルを載せます。 | Ejects the model after each step so the next model can load. |
| Eject 失敗 | 次のモデルは載せず、手動で外すまで停止します。 | Stops loading the next model until a manual eject succeeds. |

## Image Generation / 画像生成

| Item / 項目 | 日本語 | English |
| --- | --- | --- |
| キャラクター設定 | 作業中のキャラクターを選びます。 | Selects the active character. |
| キャラクター詳細 | キャラクター制作画面を開きます。 | Opens the character editor. |
| 参照ベース（推奨） | 参照画像を優先します。 | Prioritizes reference images. |
| キャラクター適応 | 保存済みキャラクター設定を優先します。 | Prioritizes the saved character profile. |
| Blender連携用 | 参照とキャラクター設定の両方を使い、後段の 3D / Blender へつなぎます。 | Uses both references and character settings for later 3D / Blender work. |
| 参照画像（6方向） | 正面、斜め、左右、背面、顔の参照を表示します。 | Shows front, three-quarter, side, back, and face references. |
| 全て確認 | 参照画像を再読み込みします。 | Reloads reference images. |
| 生成モデル | 画像生成 Provider です。Forge などは起動済み URL に接続します。 | Image provider. Forge and similar tools connect to a URL you start. |
| Checkpoint | 画像生成モデルです。未指定でも構いません。 | Optional image checkpoint. |
| VAE | 任意の VAE です。 | Optional VAE. |
| 解像度 | 生成画像の幅と高さです。 | Generated image width and height. |
| サンプラー | 画像生成のサンプラーです。 | Image sampler. |
| ステップ数 | 推論ステップ数です。 | Number of inference steps. |
| プロンプト強化 / プロンプトを強化 | LLM でプロンプトを拡張します。 | Enhances prompts with the LLM. |
| Light / Balanced / Creative | 拡張の強さです。 | Enhancement strength. |
| Danbooru Tags / Natural Language / Hybrid | 最終プロンプトの書き方です。 | Final prompt style. |
| 追加の指示 | 生成したい内容の説明です。 | Extra instructions for the shot. |
| ネガティブプロンプトを自動生成 | Negative Prompt を自動で作ります。 | Builds the negative prompt automatically. |
| ユーザー指定を最優先 | ユーザー入力を Composer で優先します。 | Keeps user-specified text first. |
| 画像を生成 | ジョブを開始し、完了まで待ちます。 | Starts a job and waits until it finishes. |
| 生成をキャンセル | 実行中の画像ジョブを止めます。 | Cancels the running image job. |
| 複数視点を生成 | 直前の画像を承認してから次方向を生成します。 | Generates the next view only after the previous image is approved. |
| ビューを承認 | 現在の複数視点結果を承認します。 | Approves the current multi-view result. |
| ビューを却下 | 現在の複数視点結果を却下し、対応 Reference の承認を外します。 | Rejects the current view and unapproves its Reference. |
| 却下ビューを再生成 | 却下した方向を外して同じ方向を再生成します。 | Removes the rejected view and generates that direction again. |
| LoRA設定 | 登録済み LoRA の強度と有効/無効を切り替えます。 | Sets LoRA weight and enable state. |
| + LoRAを追加 | LoRA 管理画面を開きます。 | Opens LoRA management. |

## Preview / プレビュー

| Item / 項目 | 日本語 | English |
| --- | --- | --- |
| 3Dビュー | GLB を回転・拡大して確認します。 | Orbits and zooms the GLB preview. |
| メッシュ情報 | 頂点数などの検査結果を表示します。 | Shows mesh inspection stats. |
| テクスチャ確認 | 生成結果の見た目を確認します。 | Reviews the generated appearance. |
| 参照セットへ追加 | 生成画像をキャラクター参照へ追加します。 | Adds the image to the character Reference Set. |
| Blenderで開く | 作業コピーを外部 Blender で開きます。 | Opens a working copy in external Blender. |
| エクスポート | FBX または GLB を出力します。 | Exports FBX or GLB. |
| 次へ | 3D 生成画面へ進みます。 | Continues to 3D generation. |

## Model Download / モデルダウンロード

| Item / 項目 | 日本語 | English |
| --- | --- | --- |
| モデルダウンロード | 初回起動時、または設定画面から開きます。 | Opens on first launch or from Settings. |
| ライセンス同意 | 確認なしでは取得しません。 | Download does not start without license confirmation. |
| enabled: false の許可 | 仮登録モデルの取得を許可します。 | Allows downloading placeholder registry models. |
| あとで行う | 初回画面を閉じ、後から手動取得できます。 | Closes the first-launch dialog so you can download later. |

## 3D / Blender

| Item / 項目 | 日本語 | English |
| --- | --- | --- |
| 3D Provider | Hunyuan3D-2mv は複数視点、Stable Fast 3D は単一画像の補助です。 | Hunyuan3D-2mv is multi-view. Stable Fast 3D is a single-image fallback. |
| Front / Left / Right / Back | 承認済みの方向別入力画像パスです。 | Approved per-view input image paths. |
| 入力を準備して検証 | 元画像を残して複製し、不足を警告します。 | Copies inputs without overwriting originals and warns about problems. |
| 3Dを生成 | ジョブを開始し、完了まで待ちます。完成扱いは承認後です。 | Starts a 3D job and waits until it finishes. Review is still required. |
| キャンセル | 実行中の 3D ジョブを止めます。 | Cancels the running 3D job. |
| Blender 実行ファイル | 自動検出できない場合の手動指定です。 | Manual Blender path if auto-detection fails. |
| 編集モデルを再取り込み | 編集結果を版専用ディレクトリへ複製して登録します。原本は残します。 | Copies the edit into a versioned folder and keeps the original. |
