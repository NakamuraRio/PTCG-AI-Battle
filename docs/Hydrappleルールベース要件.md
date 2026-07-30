# Hydrapple（カミツオロチex／メガニウム）ルールベース作成要件

作成: 2026-07-30 夜（自律作業開始時にユーザー尋問で確定）。
目的: [decks/Hydrapple/deck.csv](../decks/Hydrapple/deck.csv) の60枚を使う**純ルールベースエージェント**を、Webドメイン知識→模範プレイブック→実装→自律検証の反復で作成する。ドラパルトのルールベース強化ライン（[ルールベース強化ライン要件.md](ルールベース強化ライン要件.md)）と同じ流儀。

## 0. 決定事項（2026-07-30 ユーザー確定）

| # | 決定 | 内容 |
|---|---|---|
| HR1 | 合格基準 | **方針再現＋10体プール8,100戦で勝率40%以上**。方針再現はプレイブック由来ルーブリック（§4）で確認。参考: ドラパルトv3初版40.6%→v4改良後50.8% |
| HR2 | 用途 | **3用途全部**: ①相手プール11体目 ②BC/RL教師の種（expert-gen） ③Kaggle提出候補（build_submission検証まで通す） |
| HR3 | 実行枠 | 明朝までCPU自由（ワーカ12〜16）。既存screen `ptcg-catchup` には触らない。GPU不使用 |
| HR4 | Git | ブランチ `rulebase-hydrapple`。区切り（プレイブック完成・初版実装・採用判定）ごとにコミット。**pushしない** |
| HR5 | deck.csv | ユーザー指定60枚で固定（変更しない）。ID対応は [decks/Hydrapple/デッキリスト.md](../decks/Hydrapple/デッキリスト.md) |
| HR6 | 実装骨格 | v4系: 1ファイル完結 `agent(obs_dict)->list[int]`・整数スコアリング・要素ON/OFFスイッチ・deck.csv3段探索。Turn Goal型(v5系)は実測劣位のため不採用 |
| HR7 | 採否規約 | ルールベース強化ライン要件 §4.0 準拠: 1変数ずつ・8,100戦で判定・`compare_eval.py` 2標本検定で95%帯が0を跨がないこと・採用確定は独立2回測定 |

## 1. 成果物

```
decks/Hydrapple/rulebase/rule_agent_hydrapple.py   # 本体（1ファイル完結）
decks/Hydrapple/rulebase/deck.csv                  # 60枚（decks/Hydrapple/deck.csv と同一内容）
docs/カミツオロチexメガニウム模範プレイブック.md      # Web知識の集約＋採点ルーブリック
docs/Hydrappleルールベース要件.md                   # 本ファイル
decks/Hydrapple/検証履歴.md                        # 夜間作業の全記録（時系列）
results/hydrapple_rb_*.json                        # 評価結果（8,100戦ほか）
```

## 2. 工程（夜間自律実行プラン）

1. **Phase A — Web多角収集**: デッキの回し方／入賞レシピと採用理由／カード裁定・テクニック／マッチアップと負け筋 を並列調査（Workflow）。教訓「Web知識はカードテキストの正しさしか保証しない。知識はルーブリックに、答えは測定から」を厳守
2. **Phase B — 模範プレイブック**: ドラパルト版（[ドラパルトマシマシラ模範プレイブック.md](ドラパルトマシマシラ模範プレイブック.md)）と同構成: カードテキスト裁定→ターン別理想プラン→主要判断原則→サイドプラン→負けパターン→**採点ルーブリック（自動判定ロジック付き）**
3. **Phase C — 初版実装**: rulebase_v4 の骨格（`get_card`/`set_card_counts`/`pokemon_score`/スコア帯設計）を移植し、カードID定数・攻撃プラン・特性運用をHydrapple用に書き下ろす
4. **Phase D — 疎通**: `eval_rulebase_pool.py --games 100` でクラッシュ・違反選択が無いことを確認（挙動の正しさのみ。勝率は見ない）
5. **Phase E — ベースライン**: 8,100戦測定 → 検証履歴に記録
6. **Phase F — 反復改良**: リプレイ目視（`replay_rulebase_pool.py`）＋構造化ログ（`analyze_battle_logs.py`）で欠陥を特定 → **新要素キー（既定OFF）として1個ずつ実装** → 8,100戦×compare_eval → 採用なら独立2回目で確定。これを朝まで繰り返す
7. **Phase G — 仕上げ**: ルーブリック測定・build_submission検証・相手プール登録（`configs/opponent_pool.yaml` or `OPPONENT_NAMES` 拡張の設計メモ）・最終報告

## 3. 評価コマンド（規約）

```bash
# 疎通（Phase D）
.venv/bin/python scripts/eval_rulebase_pool.py --deck Hydrapple --rulebase-dir rulebase \
    --games 100 --workers 12 --tag smoke --out results/hydrapple_rb_smoke.json

# 本測定（Phase E/F。1回≈7.5分）
.venv/bin/python scripts/eval_rulebase_pool.py --deck Hydrapple --rulebase-dir rulebase \
    --games 900 --shard-games 75 --workers 12 --tag <構成名> --out results/hydrapple_rb_<構成名>_8100.json

# 採否判定（点推定の目視比較は禁止）
.venv/bin/python scripts/compare_eval.py results/hydrapple_rb_base_8100.json results/hydrapple_rb_<候補>_8100.json --per-opponent
```

- 相手プール: `eval_rulebase_pool.py` 既定の10体（ルールベース4＋BC系）。ミラーBCは存在しないため、ドラパルト実測値との水準比較は参考に留める
- 検出力: 8,100戦で差±1.5pt。900戦スクリーニングは使わない（強化ライン要件 §4.0 の結論）
- winner's curse 対策: 採用は必ず独立2回測定（計16,200戦）で確定

## 4. 方針再現ルーブリック（Phase Bで確定させ、ここに転記）

プレイブック完成時に「AIログから自動判定できる形」で定義する。候補（Phase A前の仮置き、Web知識で修正されうる）:

- 2ターン目までのメガニウム or カミツオロチex 成立率（活力の森経由の即時進化）
- みどりのまい／じゅくせいチャージの1ターンあたり使用回数（エネ加速の稼働率）
- みつあめストーム打点効率（おいしげる成立時の期待打点との乖離）
- 1ターン目ともだちをさがす使用率（手札に持っている場合）
- セレビィ「ときをめぐる」による活力の森＋草ポケモンのサーチ活用
- サイドレース指標（先にサイド2枚以上リードされる率など既存 GameAnalyzer 指標）

## 5. 記録の規律

- すべての測定・判断・失敗は `decks/Hydrapple/検証履歴.md` に**その場で**追記（後追い記録禁止）
- 採否判定台帳は本ファイル §6 に追記していく
- 朝の最終報告: 検証履歴の末尾にサマリ（ベースライン→最終構成の勝率推移・採用/棄却要素一覧・未実装の改善候補リスト）

## 6. 採否判定台帳（作業中に追記）

| 要素キー | 内容 | 単発測定 | 複製測定 | 判定 |
|---|---|---|---|---|
| （初版=ベースライン） | v1: v4骨格+census準拠 | **40.47%** [39.4, 41.5] (8,100戦) | — | 基準 |
| A | ex完封壁(イワパレス345)対応: 免疫打点0評価+壁割り(ベイリーフ/メガニウム)昇格+エネ優先シフト | 40.14% 差-0.33pt [-1.84,+1.18] p=0.67。kangaskhan 14.6→11.9%に悪化 | — | **棄却**（逃げのエネ消費と壁割り前出しのテンポ損が上回る。免疫の「打点0評価」だけを切り出す再設計はF候補） |
| B | 主砲昇格: ベンチの準備済みカミツオロチexのみつあめ期待打点が現アタッカー+60超なら active_ready でも交代 | **44.16%** 差+3.69pt [+2.17,+5.21] z=4.75 p<0.0001。9対面中9で改善 | 測定中 | **採用候補**（複製待ち） |
| C | エネ分散: コスト充足優先+過積載回避 | 41.31% 差+0.84pt [-0.67,+2.35] p=0.28（対v1基準） | — | 判定不能（正の傾向）。B確定後に B+C vs B で再測 |
