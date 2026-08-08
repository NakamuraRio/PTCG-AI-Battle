# カミツオロチex ルールベースエージェント (Path A / v57)

v8(HydrappleV31ポート)の強い土台に、監視塔の正着とヒカリのサーチ正着(ユーザー教示・軸+経験)を
載せたルールベースエージェント。構築はニャースex不採用のヒカリ/ポケギア型。

## 構成
- `main.py`  … エージェント本体（`agent(obs_dict)` を実装）
- `deck.csv` … 60枚デッキ（カミツオロチex / メガニウム / オーガポンex 草加速）
- `cg/`      … 対戦エンジン（Windows: cg.dll / Linux: libcg.so）

## 使い方（Kaggle提出と同形式）
`main.py` と同じ階層に `deck.csv` と `cg/` を置いて実行する。
`agent(obs_dict)` が選択肢のindexリストを返す。obs.select が None の初手はデッキ(60ID)を返す。

## 対6メタ勝率（各対面300戦・座席交互, 自己ベンチ実測）
dragapult 50.7% / mega_lucario 43.0% / iono 40.7% / mega_abomasnow 56.0% /
alakazam 62.3% / cynthia_garchomp 89.7% / 総合 約57%
