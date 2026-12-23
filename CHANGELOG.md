# Changelog

このファイルは ModelForge の変更履歴を記録します。過去の架空バージョンは書きません。

## Unreleased

### Added

- GitHub 管理用の `.gitignore`、`.gitattributes`、`.env.example`
- モデルレジストリと保存先設定
- ライセンス確認付きのモデルダウンロード CLI
- モデル取得ドキュメント、README、CONTRIBUTING、軽量 CI
- 画像生成 Provider、Prompt Enhancement、Character、LoRA、Multi-view、API、UI
- 3D 生成 Provider、入力処理、Artifact、FBX / GLB Export
- Blender 検出、起動、再取り込み、Version 比較
- UI 各項目の日本語 / 英語説明
- 低 VRAM 向けのモデル順次ロードと使用後 eject
- 初回起動時と設定画面からのモデルダウンロード
- キャラクター選択、参照画像一覧、GPU 使用率表示
- Windows 向け `start.bat`。Python 3.11 を要求し、`.venv` が無ければ作成して依存パッケージを入れる
- 複数視点の「承認して次方向を生成」と、LoRA 管理の学習キャンセル
- 実測できる環境向けの `required_free_mb` 下限
- 画像 Checkpoint / VAE と LLM GGUF のパス指定と選択保存
- README の構成と起動手順の整理
- ダウンロード、生成、学習の GUI プログレスバー
- 初回起動と設定画面からの環境変数 GUI 保存
- ローカル llama-server と Diffusers Worker による単体の LLM 推論と画像生成
- 起動後に既定のブラウザで画面を自動で開く。`--no-browser` で無効にする
- 1 枚の立ち絵を指定する固定プロンプト欄。強化しても消えず、毎回の生成に付く
- 画像生成画面の生成アセット一覧。参照画像の枠へドラッグすると、その方向の承認済み参照になり 3D 生成の入力に入る。同じ方向の以前の承認は外れ、枠の × で参照から外せる（画像と履歴は削除しない）
- 3D キャラクタープレビューを 3D 生成画面へ移動し、同じ画面に参照画像の枠を表示
- 生成アセットの「一覧から除外」（除外表示から戻せる）と「画像を削除」（確認のうえ画像ファイルと結果を削除し、その画像を使う参照を外す。ジョブ履歴は残す）
- 方向ごとの生成ボタン（正面・斜め前・左側面・右側面・背面・顔アップ）と「全部生成」、「全方向を参照へ追加」
- 参照画像に似せた生成（ローカル Diffusers + IP-Adapter）。参照用モデルは同意して取得する
- 立ち絵向けの解像度（832 × 1216 などの選択肢を追加し、既定にする）
- 右側面を左側面の左右反転で作る指定（画面の既定はオン）
- 設定画面からの Hunyuan3D 実行環境の導入（固定コミットのソースと、版と SHA-256 を固定した依存）。Hunyuan3D Worker はモデルが無いときに自動ダウンロードせずに失敗する

### Removed

- アプリ本体の mock（画像 / 3D / LLM の mock Provider、mock 学習、UI の選択肢、`MODELFORGE_LLM_PROVIDER`）。テスト用の代役は `tests/` だけに置く

### Changed

- 既定 Provider を画像は `diffusers`、3D は `hunyuan3d-2mv` にする。`.env` や YAML に残った `mock` は既定値に置き換える
- VRAM の解放確認を省くかは Provider の宣言（`uses_local_vram`）で決め、ID 名では判定しない

### Fixed

- プロンプト強化の出力が日本語などになる問題を直す。出力は英語に限り、日本語などの追加の指示と Identity Lock は英語に翻訳して使う
- 複数視点で向きの指定がプロンプトの末尾に付き、切り捨てられて正面ばかりになる問題を直す。向きはプロンプトの先頭に入れる
- Windows で 3D 生成エンジンの導入が `msvc-runtime` の不足で失敗する問題を直す
- 左側面と右側面がどちらも左向きの画像になる問題を直す（右側面は左右反転で作る）
- 「追加の指示」を入力していると、強化した Positive プロンプトが使われず追加の指示だけで生成される問題を直す
- LLM が足す `character sheet` / `model sheet` などで複数視点の画像になるのを防ぐ
- 複数視点の生成に Checkpoint、解像度、ステップ数などの設定が渡らない問題を直す
- llama-server をコンテキスト長（`llm.context_size`、既定 16384）とスロット 1 で起動し、モデル最大長の確保で VRAM が溢れてプロンプト強化が時間切れになるのを直す。応答待ちの既定を 300 秒にし、時間切れと HTTP エラーの理由を表示する
- 3D モデルを画像 Checkpoint の一覧に出さず、指定された場合は理由を示して断る
- SD 1.5 の Checkpoint が SDXL 用パイプラインで読まれて生成に失敗する問題を直す
- Checkpoint / VAE / LLM のパス入力欄がラベル幅に押し込まれていたのを、一覧と同じ幅にする
- llama.cpp の latest 本文がタグを Markdown リンクで書く形式でも、エンジン導入できるようにする
- 画面の無効モデル許可を取得 API へ渡し、CLI 向け拒否文を出さないようにする
- Hugging Face の gated 取得失敗時に利用条件同意と HF_TOKEN を案内する
- HF_TOKEN 設定済みでも gated アクセス権が無い場合は、トークン再設定ではなくモデルページでの同意を案内する
- 画面右上の admin 表示を外す
- 引き取った孤児を waitpid し、ゾンビを生存とみなさず、二重 fork 孫の残存を stopped と誤申告しない
- 外部 bind 時の LAN Host を許可し、マスク済み URL の再保存で資格情報を残し、不正ポート URL を保存前に拒否する
- Identity Lock の衣装トークン重なり、アクセサリ句、negative 矛盾、リスト外色語を落とす
- data URI 実長、bufferView 無し accessor、index 値、FBX 第2 Geometry を検査し、指数表記 FBX を誤拒否しない
- llama-server の停止失敗時に管理記録を残して再試行し、成功するまで Eject 成功と申告しない。起動と停止を直列化して二重常駐を防ぎ、Diffusers 生成中は Eject 成功にしない
- エンジン取得元のホスト、タグ、サイズ、SHA-256 を検証し、pip を固定版にし、同意欄に取得元・ライセンス・容量を表示する。指定された既存 Python 環境は変更しない
- llama.cpp の実リリース形式（`**Nightly build:**`）からタグを読めるようにする
- 二重 fork の孤児が監視より先に親を回収されても stopped と誤申告しない
- URL のクエリ値とフラグメントも伏せ、手書きの不正ポート URL で環境設定の取得が 500 にならないようにする
- 404 を返す別サービスを LLM サーバとみなさず、Diffusers のロード済み申告、LoRA の重み適用、入力範囲を正しくする
- 連続ジョブで停止確認済みの Worker が次の Worker の孤児を横取りし、停止やキャンセル成功を誤申告しない
- 外部 LLM サーバが指定モデルを返さない場合は、ロード済みと申告しない
- Diffusers 環境は推移的依存まで固定し、pip の取得元を環境変数や設定ファイルで変えられないようにする
- エンジン導入にキャンセル、全体タイムアウト、失敗時の復元を追加し、状態確認の Python 実行をキャッシュする
- Diffusers の導入確認と Worker を隔離実行し、`PYTHONPATH` や user site のパッケージを導入済みと申告しない
- 独立環境の pip は SHA-256 を固定した配布物だけを入れ、実際のプロキシと CA 指定を同意欄に表示する
- エンジン導入の開始直前、digest 検証、展開でもキャンセルを反映し、展開の件数とサイズに上限を設ける
- llama.cpp だけ更新された導入失敗を明示し、サーバ停止や再ロード失敗の後にロード済みと申告しない
- エンジン状態の手動更新を連打しても、10 秒間は Python を起動し直さない

- 起動を Python 3.11 に固定し、3.12 以降へは切り替えない
- Eject 失敗時に次モデルをロードせず Scheduler を停止する
- GPU 処理を直列化し、所有者トークンで解放する
- キャンセル時に Provider 停止と eject を行う
- 未承認ビューの後続生成と、未承認 Reference の 3D 入力を拒否する
- Identity Lock を生成プロンプトの正とし、未検証 LLM JSON を拒否する
- Forge / ComfyUI で LoRA と VAE を適用し、未対応の参照画像は拒否する
- 3D 原本の上書きを防ぎ、再取り込みと Export を版付きで保存する
- Export 時にメッシュ有無、頂点数、glTF 外部参照を検査する
- `check_repo_safety.py` の誤検知と見逃しを修正する
- スキャンとモデル保存先のパストラバーサルを拒否し、外部 bind 時は API トークンを必須にする
- 学習ロックを finish で返し、画像 / 3D / 学習のキャンセル経路を追加する
- 未使用 factory の eject で画像生成を止めず、VRAM 解放を実測で確認する
- 却下・再生成時に承認済み Reference を無効化し、未対応 Provider へ参照画像を渡さない
- 切断 PNG、空の LLM プロンプト、不正な warnings を拒否する
- Multi-view の character_id を後続生成へ引き継ぐ
- 形式別の再取り込み先、失敗 Export の掃除、glTF 外部参照の同梱を行う
- GLB の BIN 長、FBX の面数、シンボリックリンク経由のスキャンを検査する
- 成功 eject 済み役割の再 unload で Scheduler が止まらないようにする
- 学習 / Worker のプロセスグループ終了と、実行中キャンセルを扱う
- `finish` の所有者確認と空き VRAM 下限を追加する
- 複数視点 UI から承認後に同じセッションの次方向を生成できるようにする
- 承認済み Reference の空パスを渡さず、CRC 正常でも壊れた IDAT の PNG を拒否する
- 未ロード Provider の finish で Scheduler が止まらないようにする
- settle 再検証で遅延した VRAM 解放を誤 halt しないようにする
- 親死亡後も Worker の子プロセスグループを止め、キャンセル後に GPU ロックを返す
- 陳腐化した ui_prefs で VAE 更新と checkpoint 未指定生成が止まらないようにする
- Forge 生成失敗時の誤 halt を防ぐ
- 3D status 確認中でもキャンセルできるようにし、停止前に cancelled と申告しない
- Worker 死亡前に GPU ロックを解放しないようにする
- 画像ジョブの二重キャンセルでも GPU ロックを解放する
- 完了済みジョブのキャンセルで状態を上書きしない
- `start.bat` が既存 `.venv` を削除せず、依存充足時は pip を省略する
- `PUT /api/env` の無認証変更を止め、実行ファイルパスと API トークンを検証する
- API トークン保存を即時反映し、URL 資格情報を応答で伏せる
- `start.bat` の `.venv` 退避確認で遅延展開の閉じ忘れを直す
- setsid した子孫 PID を記録し、残存中は stopped と申告しない
- Identity Lock の矛盾除去を衣装・髪型・体型・アクセサリ・日本語髪色へ広げる
- 未対応の img2img 指定を拒否し、Mock の img2img 申告を実態に合わせる
- Export 時に accessor / bufferView / FBX 配列の実体を突き合わせ、glTF の絶対 URI と `..` を拒否する
- Blender が無い環境では正常な `.blend` も常時拒否することを UI に明示する

### Changed

- エンハンス用 LLM の System Prompt を Character Sheet Planner に更新
- UI を明るい配色とサイドバー構成へ更新
- 画像生成画面の横スクロールを抑え、GPU 状況をサイドバー下部に固定
- `start.bat` を Python 3.11 の `.venv` 作成と依存インストール付き起動へ更新
- `start.bat` は既存 `.venv` を退避し、依存充足時は再インストールしない
