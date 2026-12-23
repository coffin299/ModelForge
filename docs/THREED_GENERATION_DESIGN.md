# 3D Generation & Blender Integration Design

## 1. 既存アーキテクチャ

調査時点の ModelForge は、単一 Python パッケージ `modelforge/` と FastAPI + 静的 HTML/JS UI で構成される。

| 項目 | 既存実装 |
| --- | --- |
| フロントエンド | `modelforge/web/` の単一ページ。React なし |
| バックエンド | FastAPI。`create_app()` で依存を組み立てる |
| DB | SQLite。画像本体は保存せずパスとメタデータのみ |
| API | `/api/image/*`、`/api/characters/*`、`/api/multiview/*` など |
| ジョブ | `generation_jobs` と `JobScheduler`。画像生成は同期完了も可 |
| ストレージ | `configs/default.yaml` と環境変数。生成物は Git 除外 |
| Character | `characters`、Identity Lock、`character_references` |
| Reference Set | `view_id` 付き参照画像。Multi-view 承認で追加 |
| 画像 Provider | diffusers / forge / comfyui / cloud |
| GPU | `GpuResourceManager`。sequential と nvidia-smi |
| 設定 | YAML、`.env.example`、環境変数 |
| Blender 連携 | なし |
| 3D 推論 | なし。`hunyuan3d-2mv` はダウンロード用の仮登録のみ |
| テスト | unittest。`tests/` の代役 Provider を使い、CI は実モデルを使わない |

既存の命名は `Provider`、`Service`、`Manager`、`new_id()` 接頭辞に揃える。既存の画像生成 API と UI は維持する。

## 2. 追加モジュール

```text
modelforge/threed/          Provider、入力処理、Job、Artifact、Export
modelforge/blender/         検出、起動、再取り込み、Blend 管理
modelforge/workers/         Hunyuan3D / SF3D / Blender の独立 Worker
modelforge/rigging/         将来拡張の境界だけ置く
configs/threed_providers.yaml
docs/THREED_GENERATION_DESIGN.md
```

## 3. 既存モジュールとの接続

- Character の `character_references` から方向別画像を抽出する。未承認 Reference は 3D 入力に使わない
- 方向間で同一ハッシュの画像、破損画像は Provider 起動前に失敗させる
- Multi-view は直前ビューが承認されるまで次方向を生成しない。却下や再生成では対応する Reference の承認を外す。Forge / ComfyUI など参照画像非対応の Provider へは `reference_images` を渡さない
- Multi-view の `view_id`（`front`、`left_side`、`right_side`、`back`、`front_three_quarter`、`face_closeup`）を維持する
- GPU 排他に `threed` と `blender` 役割を追加する
- 低 VRAM 時は画像モデルを eject してから 3D Worker を起動し、Worker 終了後に VRAM を解放する
- 3D の status 確認は `to_thread` で行い、キャンセル済みなら生成しない。止まっていないときは `cancelled` と申告しない
- GPU ロックは Worker 死亡後に解放し、次の prepare でも旧 Worker の死亡を確認する
- モデル取得は既存 registry / license gate / download CLI を使う
- UI は既存ページへ 3D と Blender の区画を追加する

## 4. データベース変更

既存テーブルは変更しない。次を追加する。

- `threed_jobs`
- `threed_artifacts`
- `blender_projects`

画像本体やメッシュ本体は DB に入れない。

## 5. 新規依存関係

本体環境へ追加するのは既存機能で足りる範囲に留める。

- 画像検査と正規化は標準ライブラリの PNG 解析と、任意の Pillow があればそれを使う
- torch、hy3dgen、sf3d、trimesh は Worker 環境専用。Hunyuan3D の環境は、同意後に固定コミットの形状生成コードと版・SHA-256 固定の依存を `runtime/engines` へ導入できる。Worker は取得済みモデルだけを読み、自動ダウンロードしない
- Three.js は UI プレビュー用に CDN から読む。失敗時は統計表示へ落とす
- Blender はユーザー所有の外部実行ファイルだけを使う

既存 Python / ComfyUI / Forge 環境へパッケージを入れない。

## 6. 公式仕様として確認できたこと

Hunyuan3D-2mv:

- 入力は独立画像の辞書。キーは `front`、`left`、`back`、任意で `right`
- Three-quarter と Face Close-up は公式入力に無いので渡さない
- コンタクトシートを単一入力にしない
- 形状生成の出力は trimesh。GLB 保存が公式例にある
- テクスチャは別モデル Hunyuan3D-Paint。2mv 本体だけではテクスチャ生成済みと扱わない
- 公式 README は形状生成 6 GB VRAM、形状+テクスチャ合計 16 GB と記載

Stable Fast 3D:

- 単一画像から GLB を出す補助 Provider
- 入力目安は 512x512
- 公式 README は単一画像で約 6 GB VRAM
- モデルは Hugging Face で gated
- マルチビュー生成の代替にはしない

ライセンス:

- Hunyuan3D: Tencent Hunyuan 3D 2.0 Community License。EU / UK / 韓国では適用外
- SF3D: Stability AI Community License。年商 100 万米ドル超の商用は Enterprise License

未確認のチェックサムや VRAM 値は registry で Unknown / null のままにする。

## 7. 実装フェーズ

1. Provider Interface、Registry 参照、Job、Artifact
2. 入力処理、Hunyuan3D / SF3D Adapter、独立 Worker
3. GLB / FBX Export とテクスチャ同梱。`has_mesh` と頂点数、glTF 外部参照、accessor / bufferView / FBX 配列の実体、data URI の実長、index 値の範囲、FBX の全 Geometry を検査する。指数表記の FBX 数値は拒否しない。外部 URI はモデルと同じディレクトリ配下だけを許可し、絶対パスと `..` は拒否する
4. Blender 検出、起動、Blend 管理
5. 再取り込みと Version 比較。編集結果は `reimport/{format}/vNNN` へ複製し、原本は上書きしない。メッシュを確認できないファイルは登録しない。Blender が無い環境では、正常な `.blend` も常時拒否する
6. UI、プレビュー、Docs、代役 Provider でのテスト

実 Hunyuan3D / SF3D 推論は、ユーザーが独立環境とモデルを用意した場合だけ実行する。未導入なら成功したように見せない。
