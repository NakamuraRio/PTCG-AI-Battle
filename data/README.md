# data/ — コンペ提供データの配置

Gitには **追跡されません**（`data/raw/*` は `.gitignore` 対象）。

## 取得手順
1. Kaggle API を設定（`~/.kaggle/kaggle.json` に認証情報）。
2. リポジトリ直下で:
   ```bash
   bash scripts/download_data.sh
   ```
   または手動で以下を `data/raw/` に配置:
   - `EN Card Data.csv` / `JP Card Data.csv`  … 全1267種のカードメタデータ
   - `Card_ID_List_EN.pdf` / `Card_ID_List_JP.pdf`
   - シミュレータSDK（配布形態に合わせ `data/raw/sdk/` 等へ）
   - 高評価エピソードのリプレイ（IL用）→ `data/raw/replays/`

## 想定レイアウト
```
data/raw/
├── EN Card Data.csv
├── JP Card Data.csv
├── sdk/                # 提供シミュレータ（ptcg_env が sdk_adapter 経由で利用）
└── replays/*.json      # IL用軌跡
```
