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

### Changed

- エンハンス用 LLM の System Prompt を Character Sheet Planner に更新
- UI を明るい配色とサイドバー構成へ更新
- 画像生成画面の横スクロールを抑え、GPU 状況をサイドバー下部に固定
