"""ModelForge の単体テストパッケージ。"""

from tests.fakes import install_fake_providers

# 実モデルを使わず経路を確かめる代役を、テスト実行中だけ登録する。
install_fake_providers()
