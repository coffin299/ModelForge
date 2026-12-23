# Image Generation Design

## 1. 既存プロジェクト調査結果

調査日時点の ModelForge は、GitHub 管理基盤とモデル取得基盤のみを持つ。

| 項目 | 状態 |
| --- | --- |
| ディレクトリ構成 | `modelforge/` Python パッケージ、`configs/`、`docs/`、`tests/` |
| フロントエンド | なし |
| バックエンド API | なし。CLI はモデル一覧・取得のみ |
| DB | なし |
| 非同期ジョブ | なし |
| GPU リソース管理 | なし |
| モデル管理 | `configs/models/registry.yaml` とダウンロード CLI |
| ファイル管理 | 保存先 YAML と環境変数。モデル本体は Git 除外 |
| 設定管理 | `configs/default.yaml`、`.env.example`、環境変数 |
| テスト | unittest。ダウンロード、ライセンス、検証 |
| Git | `main`、リモート `coffin299/ModelForge`。大容量モデルは未追跡 |

既存のダウンロード、ライセンスゲート、`.gitignore` は維持する。画像生成機能は追加であり、既存 CLI を削除しない。

ComfyUI / Forge / 既存 Python 環境への強制インストールは行わない。Provider は外部 URL へ接続するだけにする。

## 2. 追加方針

- ModelForge は Stable Diffusion を再実装せず、ユーザー所有の生成環境を統合する。
- 特定 Checkpoint / VAE を必須にしない。
- Qwen はプロンプトエンハンス専用。画像生成モデルとして扱わない。
- 画像、LoRA、Checkpoint、学習データは Git に置かない。
- CI では `tests/` 内の代役 Provider を使い、実機モデルを要求しない。アプリ本体に mock Provider は置かない。
- 学習・Diffusers 推論は独立 Worker とし、本体環境へ torch 等を入れない。

## 3. 追加後の構成

```text
modelforge/
  image/          Provider、Job、生成管理
  prompt/         LLM、System Prompt、Composer
  character/      Profile、Identity Lock、Reference
  lora/           Library、Stack、互換性
  training/       Dataset、Worker、評価
  multiview/      View Planner と順次生成
  gpu/            リソース管理
  db/             SQLite スキーマとアクセス
  api/            FastAPI
  web/            画像生成 UI
```

## 4. 保存先

既定はリポジトリ配下の Git 除外ディレクトリ。`configs/default.yaml` と環境変数で変更できる。

- models / loras / llm
- characters
- generated
- cache
- SQLite は `runtime/modelforge.sqlite3`

画像本体とモデル本体は DB に保存せず、パスとメタデータだけを保存する。

## 5. Provider

共通インターフェース:

- ImageGenerationProvider
- PromptEnhancementProvider
- TrainingProvider
- Cloud Provider Adapter

初期実装:

- forge: 外部 Forge API
- comfyui: 外部 ComfyUI API。Workflow は Adapter 内
- diffusers: 独立 Worker。未導入なら明確に失敗。導入後は選択 Checkpoint から txt2img する。SD 1.5 / SDXL の単一ファイルに対応する。SDXL 用クラスで読んで第 2 テキストエンコーダが無ければ SD 1.5 系として読み直す。safetensors のキーに `model.diffusion_model.` が無いファイル（3D モデルなど）は一覧に出さず、Worker を起動する前に断る
- 自分で起動する llama-server は `-np 1` と `-c llm.context_size`（既定 16384、0 はモデル最大長）を指定する。未指定だとモデル最大長の KV キャッシュで VRAM が溢れる
- cloud: インターフェースと Capability。具体サービスは未接続の Adapter
- LLM: llama.cpp OpenAI 互換 API
- 画像 Checkpoint / VAE と LLM GGUF はファイルパスで指定し、`runtime/ui_prefs.json` に保存する。削除済みの保存パスは空へ落とし、未指定項目は再検証しない。LLM の名前指定は `.gguf` 必須。画像の名前指定は対応拡張子必須。手編集の不正値は GET で空へ落とす。保存失敗は UI に理由を出す
- 外部 llama.cpp が応答すればそれを使う。応答が無く、GGUF と llama-server があるときは ModelForge がローカル起動する。自分が起動したサーバは eject 時に止める。ユーザーが先に起動したサーバは止めない。停止を確認できないときは管理記録を残して `ejected: False` とし、次の eject で同じプロセスの停止を再試行する。起動と停止はロックで直列化し、停止できないうちは新しいサーバを起動しない。起動待ち中の停止要求やキャンセルは起動を中止する。`/models` が 2xx の OpenAI 互換応答でなければ LLM サーバとみなさない。外部サーバは `/models` のモデル ID（パスと `.gguf` を除いた名前）が指定モデルと一致しなければ、利用可能ともロード済みとも申告しない。Diffusers の導入確認と Worker は `-I -B` で隔離実行し、`PYTHONPATH` と user site を読まない（Worker はファイルパスで起動する）。エンジン導入は torch と依存のロックファイルを `--no-deps --require-hashes` で入れて `pip check` し、プロキシと CA の指定は引き継いで画面に表示する。受付は同期で行い、開始前・digest 検証中・展開中のキャンセルを反映する（接続と受信の無応答中は最大 30 秒）。展開は 10,000 件と 8GiB までとする。llama.cpp 更新後の Diffusers 失敗は部分成功として知らせる。エンジン導入はvenv と llama.cpp は退避または作業ディレクトリで入れ替え、キャンセルや 2 時間超過では子プロセスの停止を確認してから元へ戻す。停止を確認できないときは消さず、次の導入で復元する。Worker の付け替え孤児は、直接の親子・グループ・cgroup で確認した記録を優先し、時刻だけの推定は他 Worker を除外する根拠にしない。停止確認済みの Worker は、出生前に起動した新しい Worker へ推定分を譲る。Diffusers の生成 Worker が実行中の間は eject 成功と申告しない。エンジンの取得は https の GitHub 許可ホストだけを使い、リダイレクト先も確認し、タグ形式・サイズ上限・SHA-256 を検証してから展開する

接続できない場合はエラーを返し、成功したように見せない。

## 6. プロンプト

固定 System Prompt はバージョン管理する。ユーザー入力では上書きしない。
現行は `configs/prompts/enhance_v2.txt` の Character Sheet Planner。
LLM は 6 ビュー分の独立プロンプトを JSON で返す。

出力は英語に限る。多言語の入力は `user_input_en` と `identity_lock_en` に翻訳させ、Composer には翻訳版を渡す。英字以外の文字が残る、または翻訳が欠ける応答は作り直させ、再試行しても直らなければエラーにする。Lock の英訳は翻訳元と組にしてキャラクターの Profile に保存し、画像生成と複数視点でも使う（Lock を書き換えた項目の訳は使わない）。

Composer の優先順位:

1. Identity Lock
2. ユーザー明示指定
3. 固定プロンプト
4. LLM 補完
5. モデル別 Formatter

LLM 出力は JSON Schema で検証する。失敗時はユーザー入力を保持する。生成入口でも `llm_payload` を検証し、未検証 JSON は Provider へ渡さない。`llm_payload` が無い生成では `positive_prompt` を `user_input` より優先する。固定プロンプト（`fixed_positive` / `fixed_negative`）は先頭に置き、LLM 出力の `character sheet`、`model sheet`、`turnaround`、`multiple views` などは除く。`face_closeup` では全身と立ち姿の句を外す。`positive_prompt` を指定しても Composer 結果を正とし、Identity Lock と矛盾する髪色・目色・衣装・髪型・体型・アクセサリは下位句から除く。衣装はトークン1語の重なりでは残さず、リスト外の色語や `長い髪` も矛盾として扱う。negative 内の Lock 打ち消しも除く。存在しない `character_id` は拒否する。

## 7. GPU と低 VRAM

`gpu_mode: sequential` に加え、`eject_after_use: true` を既定にする。

1. 次の役割を始める前に、他役割のモデルを eject する
2. 必要なモデルだけロードして処理する
3. 処理後にそのモデルを VRAM から外す
4. VRAM 不足なら全 eject のあと再計測する

Forge は `/sdapi/v1/unload-checkpoint`、ComfyUI は `/free` を使う。自分で起動した llama-server はプロセス停止で外す。外部 llama.cpp は unload API があれば呼び、ユーザーのサーバプロセスは止めない。unload できない場合は警告を返し、解放できたふりはしない。

追加の制御:

1. `prepare` から `finish` までをロックで直列化し、`gpu_mode` に関係なく同時実行は 1 役割にする
2. 排他判定は eject より前に行い、GPU 解放は所有者トークンが一致したときだけ行う
3. Eject 失敗時は常駐記録を残して Scheduler を止め、手動 eject が成功するまで新規ロードしない
4. キャンセル時も Provider へ停止を伝え、finally で必ず eject する
5. `eject_after_use` のリクエスト上書きはそのジョブだけに適用し、全体設定は変えない
6. Forge / ComfyUI は LoRA と VAE を実際に適用し、参照画像は未対応なら拒否する
7. 成功 eject 済みの役割は factory で再 unload しない。`finish` は所有者トークンが一致したときだけロックを返す
8. 学習 / 3D / Diffusers Worker はプロセスグループごと止め、ComfyUI キャンセルはポーリングを打ち切る
9. 実測できる環境では `required_free_mb` を開始条件に使う。これはモデル要件ではなく Scheduler の下限である
10. 未ロード / ロード失敗 / ロード前キャンセルの unload は `not_loaded` とし、VRAM が減っていなくても Scheduler を止めない。本当にロードされていたのに解放を確認できない場合は従来通り停止する
11. settle 再検証では、1 回目に落とした `ejected` を減少確認で復元する。直後の二重 `finish` は同じ結果を返し、再 unload しない
12. Worker は起動時にプロセスグループ ID を保存し、親死亡後もグループ全体を止める。キャンセルは待機へ伝え、止まったときだけ成功と返す
13. Forge は txt2img 成功後にだけロード済みとし、生成失敗では Scheduler を止めない。本当にロード済みで解放未確認なら停止する
14. 3D の status 確認は `to_thread` で行い、キャンセル済みなら生成しない。止まっていないときは `cancelled` と申告しない
15. 画像 / 3D の GPU ロックは Worker 死亡後に解放し、次の prepare でも旧 Worker の死亡を確認する
16. モデル取得、画像 / 3D 生成、学習の進行状況は GUI のプログレスバーへ出す。取得ジョブはファイル名、容量、全体比率を返す
17. ローカル VRAM を使わない Provider（cloud）は `uses_local_vram = False` を宣言し、解放の実測確認と 3D の VRAM 要件を省く。Provider ID の名前では判定しない

## 8. 未検証事項

- 実機 Forge / ComfyUI の疎通
- 実機 Qwen GGUF と llama.cpp の MTP 対応
- 実機 LoRA 学習ツールの接続
- 実 Checkpoint による生成品質

これらは代役 Provider のテストとは別に報告する。

## 9. 起動

```bat
py -3.11 -m pip install -r requirements.txt
start.bat
py -3.11 -m modelforge serve
```

`start.bat` と `serve` は Python 3.11 を要求する。`start.bat` は `py -3.11` で `.venv` を用意し、3.11 以外の `.venv` は削除せず退避する。依存が揃っていれば pip を省略する。`serve` 自体は仮想環境を作らない。`serve` は待ち受けを開始できたときだけ既定のブラウザで画面を開き（全インターフェース待ち受けはループバックで開く）、`--no-browser` で無効にする。画像ジョブの二重キャンセルでも finish と GPU ロック解放を最後まで行う。

既定 URL は `http://127.0.0.1:8765`。初期画像生成 Provider は diffusers、3D は hunyuan3d-2mv。旧設定の `mock` は既定値に置き換え、学習は `MODELFORGE_LORA_TRAINER` が無ければ失敗する。初回起動では環境設定画面を出し、`HF_TOKEN` などを `.env` へ保存できる。`PUT /api/env` は画面の CSRF か現在の API トークンが無いと拒否する。実行ファイルパスは絶対パス・実在・許可した名前または拡張子を確認する。`MODELFORGE_API_TOKEN` は保存直後から認証へ使い、無認証では消去できない。URL 資格情報は応答で伏せ、`.env` は所有者だけが読める権限で書き、固定名 `.env.tmp` は使わない。秘密値は API 応答へ含めない。gated モデルはトークン設定後も、同じ Hugging Face アカウントで利用条件へ同意していないと取得できない。未対応の `init_image` / `denoise` は黙殺せず拒否する。画像が確定していない submitted 結果へ `result_id` は発行しない。

既定のループバック待ち受けはローカル専用で、トークン未設定の外部公開はしない。`--host 0.0.0.0` などループバック以外で待ち受ける場合は `MODELFORGE_API_TOKEN` が必要。外部 bind 時は、このマシンの LAN IP とホスト名を Host 許可へ足す。`MODELFORGE_ALLOWED_HOSTS` で追加 Host を指定できる。`evil.example` のような別名 Host は拒否する。トークン設定時は `/api/` と `/docs` に `Authorization: Bearer` または `X-ModelForge-Token` が必要。比較は定数時間で行う。モデルスキャンは `models` / `loras` / `llm` 配下だけを許可し、解決後にルート外へ出るシンボリックリンクは数えない。`.env*`、`.envrc`、`id_rsa`、`credentials.json` は読み込み拒否する。URL の認証情報・クエリの値・フラグメントは応答とエラー文で伏せ、マスク済み URL の再保存では既存値を残し、伏せ字を残した編集は拒否する。不正なポートの URL は保存前に拒否する。

画像生成は `/api/image/jobs` で開始し、job_id を返してからキャンセルできるようにする。Worker の setsid 子孫と、subreaper 配下へ付け替わった子孫は PID と開始時刻で残存確認する。引き取ったゾンビは Popen の子を横取りせず waitpid し、ゾンビを生存とはみなさない。孫が残っているときは stopped と申告しない。subreaper は Popen より前に有効化し、直近の起動から短い間と、停止を確認できていない Worker がある間は外さない。付け替わった孤児の帰属は監視の速さではなく開始時刻（Worker 起動から停止確認まで）で判定し、停止は 2 回続けて確認する。学習は queued で返し、終了時に `finish("training")` で GPU ロックを返す。複数視点 API は既定では承認後に次方向を生成する。画面は `auto=true` で承認を待たず、`view=` で方向を指定する（3D 入力は承認済み参照だけのまま）。ビューの向きの指定（`view_prompt`）は CLIP の切り捨てを避けて Positive の先頭に置き、横と後ろでは正面向けの語（後ろはさらに顔の語）を Positive から、そのビュー自身の向きを Negative から除く。`use_reference` を指定した生成は、その方向の承認済み参照（無ければ正面）を IP-Adapter に渡す。参照は白の余白で正方形にしてから渡し、切り抜かない。参照や参照用モデルが無い、または Provider が未対応なら、プロンプトだけで代用せずエラーにする。承認済み結果の `image_path` が空なら参照画像として渡さない。

生成アセットを参照画像の枠へ置くと、`POST /api/characters/{id}/references` へ `approved` と `replace` を送る。`replace` は同じ方向（`left` と `left_side` などの別名を含む）の承認を外してから追加する。行と画像は削除しない。3D 入力は承認済み参照だけを使う。複数視点の承認は従来どおり追加のみで、同じ方向に承認済み参照があれば先のものを使う。

除外は `POST /api/image/results/{id}/exclude` で `metadata_json` の `excluded` を切り替える（DB の列は増やさない）。一覧は `GET /api/image/results?excluded=` で分ける。削除は `DELETE /api/image/results/{id}` で、許可ルート内の画像ファイルだけを消し、全キャラクターの該当参照の承認を外し、複数視点結果の `image_path` を空にしてから結果の行を削除する。ジョブ履歴は残す。

