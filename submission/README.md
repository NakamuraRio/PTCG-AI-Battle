# submission/ — Kaggle提出

`main.py` は **学習依存を持たない軽量推論エージェント**。
`models/` の学習済み重みを読み、観測→合法手マスク→行動 を返す。

提出前チェック:
- torch と最小限の依存のみで `main.py` が import できること
- 重みファイル（例 `models/policy_latest.pt`）を同梱 or パスを合わせること
- 例外時は合法手からのフォールバック（ランダム）で必ず合法手を返すこと
