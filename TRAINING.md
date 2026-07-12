# 学習操作リファレンス

学習・評価・監視・提出のコマンド集。**このファイルは「今動く最新コマンドだけ」を載せる**（過去の履歴・経緯は README / [PROGRESS.md](PROGRESS.md) / git log を参照）。最終更新: 2026-07-03。

デッキ中心レイアウト: 成果物は `decks/<DECK>/{models,replays/<RUN>,runs/<RUN>}` にまとまる。多くは `make <target> DECK=<デッキ名>` で呼ぶ。Makefile の全ターゲットは `grep '##' Makefile` で一覧できる。

---

## 現状スナップショット（2026-07-03）

**本命ライン = Soft Distillation v3**（`src/ptcg_rl/soft_distill_v3/`, 旧BC/PPOと完全分離）。

| 項目 | 値 |
|---|---|
| 教師(rule-base本体) | フーディン vs サンプル4種 **総合58%**（drag32 / iono52 / luca63 / abom86） |
| **BC v3（Soft Distill）** | **平均51.8%**（luca65/iono42/drag23/abom77）= 教師の89%。`bc_soft_distill_v3.pt` |
| v3 PPO（BC v3→自己対戦RL） | 固定4相手×100戦で**73.3%**（luca80/iono74/drag44/abom95）。`soft_ppo_best.pt` |
| RUDDER Phase 0 | 完了。勝敗予測AUC=0.965、寄与seed相関=0.753。行動増分gateは未達のためPPO接続は保留 |
| RUDDER Phase 1–3 | Phase 1=8,000ゲーム収集完了。Phase 2全量の行動増分=-1.6%でFAIL。Phase 3実装済み、本実行は禁止。RUDDERはPPOへ接続しない |
| 旧ライン（v2, 非推奨） | PointerActorCritic。BC v2=19.8%、PPO 4M step でピーク0.42→最終0.23（不安定） |

**方針**: ゼロPPOはルールベースに勝てず、v2 BCも特徴量の情報天井(top1≈86%)で頭打ち。→ **v3 = rule-base の全option scoreを soft蒸留＋History GRU で履歴を観測化**し天井を突破（詳細は PROGRESS.md）。以降のワークフローは v3 を主に記述する。

---

## v3 Soft Distillation ワークフロー（本命・現行）

```bash
# 1) 教師データ生成（rule-base の option score 付き。data/expert_soft_v3/ に分離保存）
make gen-soft-expert DECK=Alakazam GAMES=3000

# 2) BC v3 学習（GPU背景）→ decks/<DECK>/models/bc_soft_distill_v3.pt
make bc-soft-bg DECK=Alakazam
tail -f decks/Alakazam/logs/train_soft_v3.log

# 3) BC v3 評価（4相手×100戦, 日本語テーブル）
make eval-soft DECK=Alakazam GAMES=100 OUT=results/alakazam_soft_v3.json

# 4) v3 PPO（BC v3で初期化＋KLアンカー, 自己対戦0.4:ルールベース0.6）
make soft-ppo-bg DECK=Alakazam STEPS=2000000          # 新規
make soft-ppo-bg DECK=Alakazam INIT=decks/Alakazam/models/soft_ppo_latest.pt  # 続きから
tail -f decks/Alakazam/logs/train_soft_ppo.log

# 5) v3 PPO 評価（ベスト重み）
make eval-soft DECK=Alakazam GAMES=100 \
    CHECKPOINT=decks/Alakazam/models/soft_ppo_best.pt OUT=results/alakazam_soft_ppo.json
```

- v3のアーキ・次元は checkpoint に内包されるため `--hidden` 等の指定は不要。
- セッション名: BC=`ptcg-softbc-<DECK>`、PPO=`ptcg-softppo-<DECK>`。
- TBタグは旧PPOと整合済（`1_成績/勝率(平均_vs_ルールベース4種)` 等）→ 旧PPO runと同一グラフで比較可。

---

## Hybrid PIMC-MCTS v1（オンライン探索）

OpeningはAlakazam rule-base、Midgameは`soft_ppo_best.pt`、Critical/Endgameの
MAIN単一選択はbelief-aware PIMC-PUCTへ送る。相手デッキbeliefは
`configs/meta_decks.yaml`の5つの60枚CSV＋Unknown 10%から開始し、公開済み
card ID/serialで逐次更新する。

```bash
# 配線・速度スモーク
make eval-hybrid GAMES=1 TIME_BUDGET=0.05 DETS=1 SIMS=4

# 固定4相手×100戦の本評価（既存15戦結果を残すため別名で開始）
make eval-hybrid GAMES=100 OUT=results/alakazam_hybrid_mcts_long.json

# 長時間の本評価をscreenでバックグラウンド実行（SSH切断後も継続）
screen -dmS ptcg-hybrid-eval bash -c \
  'cd /home/nakamura/PTCG-AI-Battle && make eval-hybrid GAMES=100 \
  OUT=results/alakazam_hybrid_mcts_long.json > decks/Alakazam/logs/eval_hybrid.log 2>&1'

# 相手を絞った調整
make eval-hybrid GAMES=20 OPPONENTS=dragapult \
    TIME_BUDGET=2 DETS=8 SIMS=128 OUT=results/alakazam_hybrid_dragapult.json
```

`RESUME=1`は「再開可能なら再開、成果物がまだ1つもなければ新規開始」として扱う。
そのため、初回から`RESUME=1`を付けてバックグラウンド実行してよい。集計JSONだけが
存在してゲーム単位stateがない旧評価は安全に再開できないため拒否する。その場合は
新しい`OUT`を使うか、`RESUME`を外して`OVERWRITE=1`で最初から評価する。

バックグラウンド評価の操作:

```bash
# 進捗確認
tail -f decks/Alakazam/logs/eval_hybrid.log
jq '.games | length' results/alakazam_hybrid_mcts_long.state.json

# セッション一覧・再接続
screen -ls
screen -r ptcg-hybrid-eval

# 中断後の再開（GAMES/OUT/探索overrideは開始時と完全一致させる）
screen -dmS ptcg-hybrid-eval bash -c \
  'cd /home/nakamura/PTCG-AI-Battle && make eval-hybrid GAMES=100 RESUME=1 \
  OUT=results/alakazam_hybrid_mcts_long.json >> decks/Alakazam/logs/eval_hybrid.log 2>&1'

# 評価を停止
screen -S ptcg-hybrid-eval -X quit
```

各ゲーム終了直後に
`results/alakazam_hybrid_mcts_long.state.json`へ原子的に保存し、集計JSONも更新する。
中断された試合だけは未保存なので再実行され、完了済み`opponent × game_index`は
`RESUME=1`でスキップされる。stateにはゲーム別勝敗・side・探索量・belief・
`phase × selected policy`を保持する。設定YAML/checkpointのSHA-256または評価条件が
開始時と異なる場合は、異なる実験の混在を防ぐためresumeを拒否する。

既存のOUT/stateがある状態で新規実行すると誤上書き防止で停止する。意図的に新規実行で
置き換える場合だけ`OVERWRITE=1`を指定する。

主要設定:

- `configs/mcts_expert_v1.yaml`: phase/criticality、PUCT、時間bank、探索量
- `configs/meta_decks.yaml`: archetype/variant CSVとprior
- `src/ptcg_rl/mcts_expert/`: catalog、belief、phase、router、PUCT

online MCTSの固定評価がpromotion gateを通るまで、root visit蒸留
（Expert Iteration）は開始しない。

---

## RUDDERオフライン検証

既存soft-v3教師データをゲーム単位で分割し、State-onlyとState+Actionの
causal GRUを比較する。PPOの報酬・重みは変更しない。

```bash
# 全3,000ゲームで実行。初回は約5.1GBの教師shardから圧縮cacheを生成
make rudder-phase0 DECK=Alakazam

# 配線確認用
make rudder-phase0 DECK=Alakazam MAX_GAMES=100 EPOCHS=1

# 詳細設定
$EDITOR configs/rudder_phase0.yaml
```

成果物:

- `data/rudder/Alakazam/phase0_compact.pt`: 圧縮ゲーム系列
- `decks/Alakazam/models/rudder_phase0/`: seed別Return Predictor
- `results/alakazam_rudder_phase0_metrics.json`: 全指標・control・寄与上位
- `results/alakazam_rudder_phase0_report.md`: 判定要約

制約: 既存soft-v3データはepsilon探索時に教師予定行動と実行行動が一致しないため、
Phase 0の寄与値をPPO報酬へ直接使用しない。Phase 1の専用collectorで再検証する。

### Phase 1: 行動帰属用trajectory収集

3つの固定behavior checkpointをtemperature samplingし、公式4相手・両サイドで
実行行動と厳密なbehavior propensityを保存する。既定は8,000ゲーム、
100ゲーム/shard。中断後は同じ設定・checkpoint hashに限り再開できる。

```bash
# 背景収集（data/rudder/Alakazam/phase1_v1）
make rudder-collect-bg DECK=Alakazam GAMES=8000 SHARD_GAMES=100
tail -f decks/Alakazam/logs/collect_rudder_phase1.log

# 中断後の再開
make rudder-collect-bg DECK=Alakazam GAMES=8000 SHARD_GAMES=100 RESUME=1

# 全shardのschema・行動・propensity・manifest整合性を検証
make rudder-validate DECK=Alakazam
```

設定は`configs/rudder_phase1.yaml`。収集中の完全なshardだけがmanifestへ反映され、
書込途中の一時ファイルは学習対象にならない。

### Phase 2: exact-action行動寄与の再検証

Phase 1のmanifestが`complete`になってから本実行する。State-onlyと
State+Actionを同一splitで比較し、action/label shuffle、seed安定性、
behavior別性能、propensity supportを含むgateレポートを生成する。
val/testはbehavior×opponent×side内で勝敗1:1に揃え、収集方策ごとの
基礎勝率だけを推定する近道を遮断する。

```bash
# Phase 1収集中の配線確認だけを行う場合
make rudder-phase2 DECK=Alakazam MAX_GAMES=300 EPOCHS=1

# Phase 1完了後の本検証
make rudder-phase2-bg DECK=Alakazam
tail -f decks/Alakazam/logs/rudder_phase2.log
```

成果物:

- `data/rudder/Alakazam/phase2_compact.pt`: exact-action固定長系列
- `data/rudder/Alakazam/phase2_attributions.pt`: testゲームの寄与・終端残差
- `decks/Alakazam/models/rudder_phase2/`: seed別Return Predictor
- `results/alakazam_rudder_phase2_metrics.json`: 全指標・control・gate
- `results/alakazam_rudder_phase2_report.md`: 判定要約

`behavior_name`と`behavior_log_prob`はReturn Predictorへ入力しない。
propensityはsupport診断専用で、Phase 2 gate通過前はPPO報酬へ接続しない。

### Phase 3: off-policy estimatorの検証

Phase 2のraw held-out testだけを使用し、各収集checkpointをtarget policyとして
実行済み行動のlog-probを再計算する。各targetのon-policy実測値を基準に、
trajectory WISとRUDDER-WPDISの誤差・ESS・順位・bootstrap CIを評価する。

```bash
# Phase 2全量gate通過後の本実行
make rudder-phase3-bg DECK=Alakazam
tail -f decks/Alakazam/logs/rudder_phase3.log

# 開発時の配線確認のみ（Phase 2 gateを迂回するため本判定には使用禁止）
.venv/bin/python scripts/rudder_phase3.py --deck Alakazam \
    --allow-provisional --max-games 30 --bootstrap-samples 20
```

成果物:

- `data/rudder/Alakazam/phase3_ope_cache.pt`: target/behavior log-prob付きOPE系列
- `results/alakazam_rudder_phase3_metrics.json`: estimator・ESS・gate全指標
- `results/alakazam_rudder_phase3_report.md`: on-policy比較と判定要約

Phase 3を通過しても、最初のPPO接続では終端報酬を残し、RUDDER寄与係数を
小さく固定したA/B実験から始める。

---

## 旧ライン（v2 PointerActorCritic, 非推奨）

BC温め（DAgger+MARWIL）→ PPO(KLアンカー)。v3が上回ったため参考のみ。

```bash
make gen-expert DECK=Alakazam GAMES=3000
make bc-dagger DECK=Alakazam ITERS=4 GAMES=400 PTEACHER=0.25 MARWIL=0.5   # → bc_init.pt
make bcrl-bg DECK=Alakazam RUN=pfsp_bcrl STEPS=2000000                    # BC→PPO
make eval DECK=Alakazam AGENT=policy CHECKPOINT=decks/Alakazam/models/policy_latest.pt
```

---

## クイックリファレンス

| やりたいこと | コマンド |
|---|---|
| **[v3] BC学習（背景）** | `make bc-soft-bg DECK=Alakazam` |
| **[v3] BC/PPO評価** | `make eval-soft DECK=Alakazam GAMES=100 CHECKPOINT=<...>.pt OUT=<...>.json` |
| **[v3] PPO学習（背景）** | `make soft-ppo-bg DECK=Alakazam STEPS=2000000`（続行は `INIT=<...>_latest.pt`） |
| **[RUDDER] オフライン成立確認** | `make rudder-phase0 DECK=Alakazam` |
| **[RUDDER] Phase 1収集/検証** | `make rudder-collect-bg DECK=Alakazam` / `make rudder-validate DECK=Alakazam` |
| **[RUDDER] Phase 2寄与再検証** | `make rudder-phase2-bg DECK=Alakazam`（Phase 1完了後） |
| **[RUDDER] Phase 3 OPE** | `make rudder-phase3-bg DECK=Alakazam`（Phase 2 gate通過後） |
| [v2] 新規学習をバックグラウンド開始 | `make selfplay-bg DECK=Alakazam RUN=pfsp_256 STEPS=2000000` |
| 学習を追加再開（増分ステップ） | `make selfplay-resume-bg DECK=Alakazam RUN=pfsp_256 STEPS=2000000` |
| 学習セッションに再接続 | `make attach DECK=Alakazam RUN=pfsp_256` |
| セッションから抜ける（学習は継続） | `Ctrl-a → d` |
| ログをリアルタイムで見る | `tail -f decks/Alakazam/logs/train.log` |
| 残りステップ数を確認 | （下記「step数の確認」） |
| チェックポイントの実力を評価 | `make eval AGENT=policy DECK=Alakazam` |
| ルールベース土台の実力を評価 | `make eval AGENT=rulebase DECK=Alakazam` |
| リプレイを一括生成（4種+ミラー） | `make replay-all DECK=Alakazam` |
| 特定の相手とのリプレイ | `make replay DECK=Alakazam OPP=dragapult` |
| 最新リプレイをテキスト要約 | `make show DECK=Alakazam` |
| TensorBoard を起動 | `make tb-bg` → ブラウザで `http://localhost:6006` |
| 提出zipを生成 | `make submit DECK=Alakazam VER=v1 NAME=ppo-selfplay` |

---

## 学習の開始・再開

`RUN` は手法の識別名（TensorBoard の run 比較・screen セッション名に反映）。省略時はスクリプトが config から自動命名する。`STEPS` は **総ステップ**（新規）または **追加ステップ**（再開）。

```bash
# 新規（ゼロから）。アーキテクチャを変えたら必ず新規で始める
make selfplay-bg DECK=Alakazam RUN=pfsp_256 STEPS=2000000

# 追加学習（resume_latest.pt から同じ曲線を継続。STEPS=増分）
make selfplay-resume-bg DECK=Alakazam RUN=pfsp_256 STEPS=2000000

# PBRS（報酬整形）版。ログは train_pbrs.log に分離
make selfplay-pbrs-bg DECK=Alakazam RUN=pbrs STEPS=2000000
make selfplay-pbrs-resume-bg DECK=Alakazam RUN=pbrs STEPS=2000000
```

### 別デッキを学習する

```bash
mkdir -p decks/<デッキ名>
# decks/<デッキ名>/deck.csv を用意してから:
make selfplay-bg DECK=<デッキ名> STEPS=2000000
```

### step 数の確認

```bash
.venv/bin/python -c "import torch; d=torch.load('decks/Alakazam/models/resume_latest.pt',map_location='cpu'); print(f'完了 {d[\"global_step\"]:,} steps / 更新{d[\"updates\"]}回')"
```

---

## バックグラウンド運用（screen）

`*-bg` 系は `screen` 内で動くため SSH 切断後も学習が続く。

```bash
screen -ls                                   # セッション一覧
make attach DECK=Alakazam RUN=pfsp_256       # 再接続（= screen -r ptcg-Alakazam-pfsp_256）
# Ctrl-a → d                                 # デタッチ（学習は止まらない）
screen -S ptcg-Alakazam-pfsp_256 -X stuff $'\003'   # グレースフル停止（保存して終了）
```

セッション名の規則: `ptcg-<DECK>-<RUN>`（PBRSは `ptcg-pbrs-<DECK>-<RUN>`、TensorBoardは `ptcg-tb`）。

---

## 監視

### ログの読み方

```bash
tail -f decks/Alakazam/logs/train.log
```

```
[反復] step 8695714 更新952 | ターン17.2 方策損失0.0023 価値損失0.0388 エントロピー0.906 KL0.0180
[評価] step 8520000 | 平均勝率0.30 μ384 [mega:0.50 iono:0.20 drag:0.10 mega:0.40] | リプレイ=...
```

| 項目 | 意味 | 健全な目安 |
|---|---|---|
| `step` | 累計決定数 | 単調増加 |
| `エントロピー` | 行動のばらつき | 進むと低下（目標0.5〜0.7。現状0.9台で高止まり＝課題） |
| `価値損失` | 勝敗予測の誤差 | 徐々に低下 |
| `KL` | 更新前後の方策変化 | 0.01〜0.05 |
| `平均勝率` | ルールベース4種への平均（評価行） | 高いほど良い |
| `μ` | TrueSkill スキル推定（**本命指標**） | 持続的な上昇を信頼 |

### TensorBoard ダッシュボード

```bash
make tb-bg     # → http://localhost:6006
```

`--logdir decks` で全デッキ・全 run を一括比較。`Filter runs` に `Alakazam/` を入れると同デッキ内比較。

| グループ | 見るべきメトリクス |
|---|---|
| `1_成績` | `TrueSkill μ`（本命）/ `サイド取得数_平均`。右肩上がりの持続が成長 |
| `3_行動タイプ比率` | `END` が50%+なら有効行動を学べていない。`ATTACK` 上昇は正常 |
| `4_学習PPO` | `entropy` 急落→探索崩壊 / `approx_KL` 0.1超続き→lr過大 |
| `5_その他/PFSP勝率EMA_*` | 各ルールベースEMA勝率。0.3〜0.6 収束で均衡 |

### μ の読み方

| μ 目安 | 意味 |
|---|---|
| 600 | 初期値（未評価） |
| 500〜600 | ルールベースの一部と互角 |
| 400〜500 | ルールベースに平均30〜40%勝てる |
| 〜390 | 現状の Alakazam pfsp_256（劣勢） |

単発スパイクは10試合サンプルのノイズ。複数評価にわたる持続的上昇だけを信頼する。

---

## 評価

チェックポイント評価とルールベース評価は **`make eval` の統一窓口** で切り替える。`AGENT=policy`（既定）で学習チェックポイント、`AGENT=rulebase` でルールベース土台を、いずれもサンプルルールベース4種と対戦させて勝率を測る。`GAMES` 既定は policy=40 / rulebase=100。

```bash
# 学習チェックポイントの評価（既定: policy_latest.pt）
make eval DECK=Alakazam                          # AGENT=policy が既定
make eval DECK=Alakazam GAMES=80                 # 試合数を増やして精度UP
make eval DECK=Alakazam CHECKPOINT=decks/Alakazam/models/policy_step_08000000.pt

# ルールベース土台の評価（チェックポイント不要）
make eval AGENT=rulebase DECK=Alakazam           # 4種 各100戦
make eval AGENT=rulebase DECK=Alakazam GAMES=30 OUT=results/alakazam_rule_vs_rule.json
```

- `AGENT=policy`: 起動ログの `アーキテクチャ : hidden=256, card_emb=64` を必ず確認（学習時と不一致だとランダム同等の結果になる）。
- `AGENT=rulebase`: cgエンジン上で実戦と同一ロジックの試合を回す（400戦≈20秒）。`decks/<DECK>/rulebase/rule_agent_*.py` を読む。
- 有効な相手名: `dragapult` / `ionos` / `mega_lucario` / `mega_abomasnow`。相手を絞るときは直接 `scripts/eval_rulebase.py --opponents dragapult,ionos` を呼ぶ。

---

## 対戦リプレイ

```bash
make replay-all DECK=Alakazam                  # 4種+ミラーを一括生成
make replay DECK=Alakazam OPP=dragapult        # OPP=self|random|mega_lucario|ionos|dragapult|mega_abomasnow
make show DECK=Alakazam                         # 直近リプレイをCLI要約
make show DECK=Alakazam RUN=pfsp_256            # 特定 run に絞り込み
```

HTML は `decks/Alakazam/replays/` に生成。`step_*.json` は公式フォーマットなので Kaggle の **Agents → Open Visualizer** にそのままアップして再生できる。

---

## 提出

```bash
make submit DECK=Alakazam VER=v1 NAME=ppo-selfplay                 # policy_latest.pt を同梱
make submit DECK=Alakazam VER=v1 NAME=ppo MODEL=decks/Alakazam/models/policy_step_08000000.pt
```

`submissions/<VER>_<NAME>.zip` が生成される（例: `submissions/v1_ppo-selfplay.zip`。main.py + deck.csv + SDK を同梱）。

---

## チェックポイント

| ファイル | 内容 | 用途 |
|---|---|---|
| `decks/<DECK>/models/resume_latest.pt` | 重み + optimizer + step | `--resume` で完全復元（再開はこれ） |
| `decks/<DECK>/models/policy_latest.pt` | 重みのみ | 評価・提出用 |
| `decks/<DECK>/models/policy_step_XXXXXXXX.pt` | 各評価時点のスナップショット | ロールバック・比較 |

`eval_every`（既定5更新）ごとに自動保存。`hidden_dim`/`card_emb` を変えると旧チェックポイントはロード不可（新規学習になる）。

---

## 現在の設定（configs/ppo_selfplay.yaml）

```yaml
policy:   { hidden_dim: 256, card_emb: 64 }
ppo:      { games_per_iter: 64, ent_coef: 0.003, lr: 3.0e-4, eval_every: 5 }
league:   { enabled: true, self_play_ratio: 0.7, alpha: 0.5, eps: 0.1, rule_based: true }
```

- `self_play_ratio: 0.7` … 7割自己対戦でポジティブ信号を確保、3割ルールベース
- `alpha: 0.5` … 苦手相手への集中度（1.0は過集中で停滞）
- PBRS版は `configs/ppo_pbrs.yaml`（`gamma: 0.997`, `ent_coef: 0.01`）、BC温め用は `configs/il_pretrain.yaml`

### チューニングの勘所

| 症状 | 対処 |
|---|---|
| μ が動かない / entropy 0.9+ で高止まり | `self_play_ratio` を上げ序盤の正信号を確保。`alpha` を下げ苦手集中を緩和 |
| mega系には勝てるが iono/drag に勝てない | 追加学習。`alpha` を 0.7 に戻して苦手へ集中 |
| entropy が 0.5 以下に急落（探索崩壊） | `ent_coef` を 0.005〜0.01 に増加 |
| approx_KL が 0.1 を超え続ける | `lr` を下げる |

---

## セットアップ・スモーク

```bash
make setup            # venv作成 + 依存導入 + editable install
make test             # 全テスト（dummy_env でグリーン）
make setup-opponents  # 公式サンプルエージェントを opponents/ に展開（評価・PFSPに必須）
make train            # PPO配線スモーク（dummy環境, 4000step）
make il               # BC温めスモーク（dummy環境）
make arena            # ベースライン対戦 + rating スモーク
```

---

## よくあるエラー

| 症状 | 原因 / 対処 |
|---|---|
| `make eval`(policy) の勝率が3%程度（ランダム同等） | 評価アーキが学習時と不一致。起動ログの `hidden=256, card_emb=64` を確認 |
| `tail -f` でログが流れない | ログ末尾に `学習完了。保存先 ->` があれば正常終了 → `selfplay-resume-bg` で再開。なければバッファリング（Makefileは `python -u` 済み） |
| 評価で対戦相手が0件 | `opponents/` 未展開 → `make setup-opponents` |
