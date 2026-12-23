# UI Guide / UI ガイド

ModelForge UI の各項目について、日本語と英語の説明です。
This guide describes each ModelForge UI item in Japanese and English.

画面は明るい背景、紫のアクセント、左サイドバー、上部タブで構成します。

## Launch / 起動

| Item / 項目 | 日本語 | English |
| --- | --- | --- |
| start.bat | Windows 用の起動バッチです。Python 3.11 だけを使い、`.venv` が無ければ作成します。3.11 以外の既存 `.venv` は削除せず退避します。依存が揃っていれば pip を省略します。起動できたら既定のブラウザで画面を開きます。`--no-browser` を付けると開きません。 | Windows launcher. Requires Python 3.11, creates `.venv` when missing, renames a non-3.11 `.venv` instead of deleting it, and skips pip when dependencies are already satisfied. Once the server is listening, it opens the UI in the default browser; pass `--no-browser` to disable. |

## Navigation / 画面移動

| Item / 項目 | 日本語 | English |
| --- | --- | --- |
| キャラクター制作 | キャラクター作成と Identity Lock を行います。 | Creates a character and saves Identity Lock. |
| 画像生成 | 参照画像、モデル、プロンプト、LoRA を指定して画像を生成します。 | Generates images from references, model settings, prompts, and LoRA. |
| 3D生成 | 方向別画像から 3D メッシュを作ります。 | Builds a 3D mesh from per-view images. |
| Blender編集 / Blender連携 | 外部 Blender で開き、編集結果を再取り込みます。 | Opens external Blender and reimports edits. |
| 最終出力 | FBX / GLB を出力します。 | Exports FBX or GLB. |
| LoRA管理 | LoRA の登録、スキャン、学習の開始とキャンセルを行います。 | Registers and scans LoRA files, and starts or cancels training. |
| 設定 | GPU、eject、ローカル推論エンジン、環境変数、モデルダウンロードを扱います。 | Manages GPU, eject, local inference engines, environment variables, and model downloads. |
| ローカルエンジンを導入 | 同意欄の上に取得元・ライセンス・容量の目安を表示します。同意後に llama-server と Diffusers 独立環境を `runtime/engines` へ入れます。llama.cpp は SHA-256 とサイズが一致しない場合は展開しません。pip は推移的依存まで版と SHA-256 を固定し、`PIP_*` 環境変数と設定ファイルは使いません。プロキシと CA の指定は引き継ぎ、同意欄に表示します。失敗時は元の環境へ戻します。llama.cpp の更新後に Diffusers が失敗した場合は、llama.cpp は更新されたままになります。本体 `.venv` と `MODELFORGE_DIFFUSERS_PYTHON` で指定した環境は変えません。同時に 2 件は実行できません。導入 API は画面の CSRF か API トークンが必要です。 | Source, license, and approximate size are shown above the consent box. After consent, installs llama-server and an isolated Diffusers environment into `runtime/engines`. llama.cpp is extracted only when SHA-256 and size match. pip packages are pinned by version and SHA-256 including transitive dependencies, and `PIP_*` variables and pip config files are ignored. Proxy and CA settings are inherited and shown in the consent area. A failed install restores the previous environment, except that llama.cpp stays updated if Diffusers fails after it. The main `.venv` and any environment set in `MODELFORGE_DIFFUSERS_PYTHON` are left unchanged. Only one install runs at a time. The install API requires the page CSRF value or an API token. |
| 3D 生成エンジンを導入 | ライセンス同意後に、固定したコミットの Hunyuan3D 形状生成コードと、版と SHA-256 を固定した依存を `runtime/engines` の専用環境へ入れます。NVIDIA GPU が必要です。Tencent Hunyuan 3D 2.0 Community License は EU・英国・韓国に適用されません。モデルは別にダウンロードします。失敗やキャンセル時は元の環境へ戻します。Hunyuan3D Python を指定している場合、その環境は変えません。 | After license consent, installs the pinned Hunyuan3D shape-generation code and pinned, hashed dependencies into a dedicated environment under `runtime/engines`. Needs an NVIDIA GPU. The Tencent Hunyuan 3D 2.0 Community License does not apply in the EU, the UK, or South Korea. The model is downloaded separately. A failed or cancelled install restores the previous environment. An environment set in Hunyuan3D Python is left unchanged. |
| 導入をキャンセル | 実行中のエンジン導入にキャンセルを要求します。停止を確認して元の環境へ戻した結果は、導入側の表示に出ます。2 時間を超えた導入も打ち切ります。 | Requests cancellation of a running engine install. The install status shows the result after processes stop and the previous environment is restored. Installs longer than 2 hours are also aborted. |
| エンジン状態を更新 | エンジンの有無を確認し直します。画面表示では確認結果を 5 分間使い回します。連打しても 10 秒間は確認し直さず、`diffusers_check_age_seconds` に確認からの秒数を表示します。`PYTHONPATH` や user site のパッケージは数えません。 | Re-checks the engines. Normal page loads reuse the last result for 5 minutes. Repeated clicks within 10 seconds reuse the result, and `diffusers_check_age_seconds` shows its age. Packages from `PYTHONPATH` or user site are not counted. |
| ログ | プロンプトとジョブ履歴を表示します。 | Shows prompt and job history. |
| ヘルプ | 接続方針と制限を表示します。 | Shows connection rules and limits. |

## GPU / VRAM

| Item / 項目 | 日本語 | English |
| --- | --- | --- |
| GPU状況 / GPU status | 使用率と VRAM 使用量を表示します。 | Shows utilization and VRAM usage. |
| GPU状態を更新 | GPU 状態を再取得します。 | Reloads GPU status. |
| モデルを VRAM から外す | LLM、画像、3D のモデルを外します。自分で起動した llama-server は止め、先に動いていた外部プロセスは止めません。 | Unloads LLM, image, and 3D models. Stops a llama-server this app started, and leaves an already running external process alone. |
| 使用後にモデルを外す | 各処理のあとで eject し、次のモデルを載せます。 | Ejects the model after each step so the next model can load. |
| Eject 失敗 | 次のモデルは載せず、手動で外すまで停止します。未起動でモデルが載っていない場合は停止しません。 | Stops loading the next model until a manual eject succeeds. A never-loaded provider does not halt the scheduler. |

## Image Generation / 画像生成

| Item / 項目 | 日本語 | English |
| --- | --- | --- |
| キャラクター設定 | 作業中のキャラクターを選びます。 | Selects the active character. |
| キャラクター詳細 | キャラクター制作画面を開きます。 | Opens the character editor. |
| 参照ベース（推奨） | 参照画像を優先します。 | Prioritizes reference images. |
| キャラクター適応 | 保存済みキャラクター設定を優先します。 | Prioritizes the saved character profile. |
| Blender連携用 | 参照とキャラクター設定の両方を使い、後段の 3D / Blender へつなぎます。 | Uses both references and character settings for later 3D / Blender work. |
| 参照画像（6方向） | 正面、斜め、左右、背面、顔の承認済み参照を表示します。生成アセットをドロップすると、その方向の参照に入れ替えます。× で参照から外します（画像は削除しません）。3D 生成画面にも同じ枠があります。 | Shows the approved front, three-quarter, side, back, and face references. Dropping a generated asset replaces that direction. × removes it from the references without deleting the image. The 3D page shows the same slots. |
| 生成アセット | 生成した画像の一覧（新しい順に最大 24 件）です。クリックで拡大し、参照画像の枠へドラッグします。キャラクター未選択でドロップすると、名前を聞いて作成します。 | Lists generated images (up to 24, newest first). Click to enlarge, drag onto a reference slot. Dropping without a selected character asks for a name and creates one. |
| 一覧から除外 / 除外した画像を表示 | 表示中の画像を一覧から隠します。画像と参照は残ります。除外表示に切り替えると「一覧へ戻す」で戻せます。 | Hides the shown image from the list. The file and references stay. Switch to the excluded view to restore it. |
| 画像を削除 | 確認のうえ表示中の画像ファイルを削除し、その画像を使う参照を外します。元に戻せません。ジョブ履歴は残ります。 | After confirmation, deletes the shown image file and unapproves references that use it. This cannot be undone. Job history remains. |
| 全て確認 | 参照画像を再読み込みします。 | Reloads reference images. |
| 生成モデル | 画像生成 Provider です。ローカル Diffusers はこのアプリが Worker を起動します。Forge などは起動済み URL に接続します。 | Image provider. Local Diffusers starts a worker in this app. Forge and similar tools connect to a URL you start. |
| Checkpoint | 画像生成モデルのファイルパスです。一覧から選ぶか直接入力し、選択内容を保存します。名前指定は対応拡張子が必須です。削除済みパスや不正値は空に戻します。ローカル Diffusers は SD 1.5 / SDXL の単一ファイルが必要で、3D モデルは一覧に出しません。 | Image checkpoint file path. Pick from the list or type a path. Name-only values must use a supported suffix. The selection is saved. Missing or invalid saved paths are cleared. Local Diffusers needs a single-file SD 1.5 / SDXL checkpoint; 3D models are not listed. |
| VAE | VAE のファイルパスです。未指定でも構いません。名前指定は対応拡張子が必須です。保存失敗時は理由を表示します。 | Optional VAE file path. Name-only values must use a supported suffix. Save failures show the reason. |
| LLMモデル | GGUF のファイルパスです。名前指定は `.gguf` 必須です。選択内容を保存します。外部サーバが無ければ、このアプリが llama-server を起動します。外部サーバは、このファイル名（未指定なら `llm.model_name`）を `/models` で返す場合だけ使います。 | GGUF file path. Name-only values must end with `.gguf`. The selection is saved. If no external server is running, this app starts llama-server. An external server is used only when its `/models` lists this file name (or `llm.model_name` when unset). |
| 解像度 | 生成画像の幅と高さです。既定は立ち絵向けの 832 × 1216（SDXL）です。SD 1.5 では 512 × 768 を選びます。 | Generated image width and height. Defaults to 832 × 1216 for standing illustrations (SDXL); pick 512 × 768 for SD 1.5. |
| サンプラー | 画像生成のサンプラーです。 | Image sampler. |
| ステップ数 | 推論ステップ数です。 | Number of inference steps. |
| プロンプト強化 / プロンプトを強化 | LLM でプロンプトを拡張します。出力は常に英語で、日本語などで書いた追加の指示と Identity Lock は翻訳します。英語にならない場合はやり直し、それでも失敗するとエラーにします。固定プロンプトは入力のまま付けます。進行中はプログレスバーを表示します。 | Enhances prompts with the LLM. Output is always English; instructions and identity locks written in Japanese or other languages are translated. Non-English output is retried and then reported as an error. Fixed prompts are added as typed. A progress bar is shown while it runs. |
| Light / Balanced / Creative | 拡張の強さです。 | Enhancement strength. |
| Danbooru Tags / Natural Language / Hybrid | 最終プロンプトの書き方です。 | Final prompt style. |
| 追加の指示 | キャラの特徴や生成したい内容の説明です。日本語などでも入力でき、強化すると英語になります。Positive 欄が空のときは、翻訳せずにこのまま生成します。 | Character features and extra instructions, in any language; enhancing turns them into English. When the positive field is empty, this text is used for generation without translation. |
| 固定プロンプト / 固定ネガティブプロンプト | 強化と生成の両方に毎回付けます。既定は 1 枚の全身立ち絵の指定です。顔アップのビューでは全身と立ち姿の指定を外します。編集した内容は再読み込みで既定に戻ります。 | Added on every enhance and generation. Defaults describe one full-body standing illustration. Full-body and standing terms are dropped for the face close-up view. Edits revert to the defaults after a reload. |
| ネガティブプロンプトを自動生成 | Negative Prompt を自動で作ります。 | Builds the negative prompt automatically. |
| ユーザー指定を最優先 | ユーザー入力を Composer で優先します。 | Keeps user-specified text first. |
| 画像を生成 | ジョブを開始し、完了まで待ちます。進行状況はプログレスバーで表示します。 | Starts a job and waits until it finishes. Progress is shown on a bar. |
| 生成をキャンセル | 実行中の画像ジョブを止めます。Worker が残っている間は `cancelling` と表示し、止まったときだけ `cancelled` にします。 | Cancels the running image job. While the worker is still running the status stays `cancelling`, and it becomes `cancelled` only after the worker stops. |
| 正面 / 斜め前 / 左側面 / 右側面 / 背面 / 顔アップ | Positive Prompt に向きの指定を先頭で足して、その方向を 1 枚作ります。作り直しにも使えます。 | Generates one image of that direction, putting the direction terms at the start of the positive prompt. Also used to redo a view. |
| 全部生成 | 6 方向を同じ設定と Seed で続けて作ります。承認は待ちません。「生成をキャンセル」は作成中の 1 枚の後で止まります。 | Generates all six directions with the same settings and seed without waiting for approval. Cancel stops after the current image. |
| 右側面は左側面を左右反転して作る | 右側面を、左側面の画像（無ければ承認済みの左側面参照）の左右反転で作ります。向きの指定だけでは左右が守られにくいためです。片側だけの装飾は逆側になるので、その場合は外します。ローカル推論エンジンが必要です。 | Makes the right side by mirroring the left-side image (or the approved left reference), since models often ignore left/right direction. One-sided accessories end up on the wrong side, so turn it off for those. Needs the local inference engine. |
| 参照画像に似せる / 強さ | 承認済みの参照画像に似せて生成します。その方向の参照が無ければ正面を使います。正面の参照と参照用モデルが無いときは、プロンプトだけで生成すると表示します。強さを上げるほど似ますが、横や後ろの向きは出にくくなります。ローカル Diffusers だけで使えます。 | Makes images resemble the approved reference images, using the front image when a direction has none. Without a front reference or the reference model, it says that only the prompt is used. Higher strength is closer to the reference but makes side and back views harder. Local Diffusers only. |
| 参照用モデルを取得 | IP-Adapter（約 3.5 GB、Apache-2.0）だけを選んでダウンロード画面を開きます。同意するまで取得しません。 | Opens the download dialog with only IP-Adapter (about 3.5 GB, Apache-2.0) selected. Nothing is downloaded without consent. |
| 全方向を参照へ追加 | 複数視点で作った画像（却下を除く）を、各方向の参照画像にします。 | Sets the generated views, except rejected ones, as the reference for each direction. |
| ビューを承認 | 現在の複数視点結果を承認します。 | Approves the current multi-view result. |
| 承認して次方向を生成 | 現在のビューを承認し、同じセッションで次方向を生成します。 | Approves the current view and generates the next view in the same session. |
| ビューを却下 | 現在の複数視点結果を却下し、同じ画像パスの承認済み Reference を外します。 | Rejects the current view and unapproves References that use the same image path. |
| 却下ビューを再生成 | 却下した方向を外して同じ方向を再生成します。 | Removes the rejected view and generates that direction again. |
| LoRA設定 | 登録済み LoRA の強度と有効/無効を切り替えます。 | Sets LoRA weight and enable state. |
| + LoRAを追加 | LoRA 管理画面を開きます。 | Opens LoRA management. |

## Preview / プレビュー

3D キャラクタープレビューは 3D 生成画面にあります。参照セットへ追加と次へは画像生成画面にあります。<br>
The 3D character preview is on the 3D Generation page. Add to Reference Set and Next are on the Image Generation page.

| Item / 項目 | 日本語 | English |
| --- | --- | --- |
| 3Dビュー | GLB を回転・拡大して確認します。 | Orbits and zooms the GLB preview. |
| メッシュ情報 | 頂点数などの検査結果を表示します。 | Shows mesh inspection stats. |
| テクスチャ確認 | 生成結果の見た目を確認します。 | Reviews the generated appearance. |
| 参照セットへ追加 | 表示中の生成画像を正面の参照にします。以前の正面参照は承認が外れます。 | Sets the shown image as the front reference. The previous front reference is unapproved. |
| Blenderで開く | 作業コピーを外部 Blender で開きます。 | Opens a working copy in external Blender. |
| エクスポート | FBX または GLB を出力します。 | Exports FBX or GLB. |
| 次へ | 3D 生成画面へ進みます。 | Continues to 3D generation. |

## Model Download / モデルダウンロード

| Item / 項目 | 日本語 | English |
| --- | --- | --- |
| 初回の環境設定 | 初回起動時に `HF_TOKEN` など必要な環境変数を入力します。あとから設定画面でも変更できます。 | On first launch, enter needed environment variables such as `HF_TOKEN`. You can change them later in Settings. |
| HF_TOKEN | gated モデル取得用です。保存後は設定済みとだけ表示し、値は再表示しません。 | Used for gated model downloads. After saving, the UI only shows that it is set. |
| 環境変数を保存 | 許可したキーだけを `.env` へ書き、同じプロセスへ反映します。API Token は保存後すぐに認証へ使い、消去には現在のトークンが必要です。URL の認証情報・クエリの値・`#` 以降は伏せます。伏せた URL をそのまま再保存すると元の値を残し、伏せ字を残したまま書き換えた URL と不正なポートの URL は保存しません。 | Writes only allowed keys to `.env` and applies them to the current process. The API token is used immediately after save, and clearing it requires the current token. URL credentials, query values, and fragments are masked. Resaving a masked URL unchanged keeps the stored value; edited URLs that still contain `***` and invalid ports are not saved. |
| モデルダウンロード | 環境設定のあと、または設定画面から開きます。 | Opens after first-launch environment setup, or from Settings. |
| ライセンス同意 | 確認なしでは取得しません。 | Download does not start without license confirmation. |
| enabled: false の許可 | 仮登録モデルの取得を許可します。画面のチェックが API へ送られます。 | Allows downloading placeholder registry models. The checkbox is sent to the API. |
| gated / HF_TOKEN | Stable Fast 3D など gated モデルは、`HF_TOKEN` に加えて、同じ Hugging Face アカウントでモデルページの利用条件へ同意する必要があります。トークン設定済みでもアクセス権が無いと 403 になります。 | Gated models such as Stable Fast 3D need `HF_TOKEN` and access approval on the model page with the same Hugging Face account. A saved token still fails with 403 until access is granted. |
| あとで行う | 初回画面を閉じ、後から手動取得できます。 | Closes the first-launch dialog so you can download later. |
| ダウンロード進捗 | 取得中のファイル名、容量、全体の進み具合をバーで表示します。 | Shows the current file, size, and overall download progress on a bar. |

## 3D / Blender

| Item / 項目 | 日本語 | English |
| --- | --- | --- |
| 3D Provider | Hunyuan3D-2mv は複数視点、Stable Fast 3D は単一画像の補助です。 | Hunyuan3D-2mv is multi-view. Stable Fast 3D is a single-image fallback. |
| Front / Left / Right / Back | 承認済みの方向別入力画像パスです。 | Approved per-view input image paths. |
| 入力を準備して検証 | 元画像を残して複製し、不足を警告します。 | Copies inputs without overwriting originals and warns about problems. |
| 3Dを生成 | ジョブを開始し、完了まで待ちます。完成扱いは承認後です。進行状況はプログレスバーで表示します。 | Starts a 3D job and waits until it finishes. Review is still required. Progress is shown on a bar. |
| キャンセル | 実行中の 3D ジョブを止めます。Worker が残っている間は `cancelling` と表示し、止まったときだけ `cancelled` にします。 | Cancels the running 3D job. While the worker is still running the status stays `cancelling`, and it becomes `cancelled` only after the worker stops. |
| Blender 実行ファイル | 自動検出できない場合の手動指定です。 | Manual Blender path if auto-detection fails. |
| 編集モデルを再取り込み | 編集結果を版専用ディレクトリへ複製して登録します。原本は残します。Blender が無い環境では、正常な `.blend` も常時拒否します。 | Copies the edit into a versioned folder and keeps the original. Without Blender, even a valid `.blend` is always rejected. |

## LoRA / 学習

| Item / 項目 | 日本語 | English |
| --- | --- | --- |
| LoRAを登録 | 指定パスの LoRA を登録します。 | Registers the LoRA at the given path. |
| フォルダをスキャン | LoRA フォルダを再スキャンします。 | Rescans the LoRA folder. |
| 学習を開始 | 指定画像で学習ジョブを開始し、`MODELFORGE_LORA_TRAINER` の外部 Worker を起動します。未設定なら失敗します。進行状況はプログレスバーで表示します。 | Starts a training job from the given image with the external worker in `MODELFORGE_LORA_TRAINER`. It fails when the worker is not set. Progress is shown on a bar. |
| 学習をキャンセル | 実行中の学習ジョブと子プロセスを止めます。 | Cancels the running training job and its child processes. |
