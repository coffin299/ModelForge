"""python -m modelforge の入口。"""

from modelforge.cli import main

# モジュール実行時は CLI の終了コードをプロセスへ返す。
if __name__ == "__main__":
    raise SystemExit(main())
