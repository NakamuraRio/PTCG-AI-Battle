# Phi v2 / PBRS PPO Report

最終更新: 2026-07-09

## 結論

Alakazam向けPBRSの次候補は、`value_phi_v2_all_pretrain_calibrated.pt` を使う
短期PBRSである。ただし、現時点でchampion更新は未達。

- `Phi v2b pretrain` は `Phi v1` より early-turn AUC とBrierを改善した。
- 校正後の `Phi v2b` は ECE を `0.0515 -> 0.0121` まで改善し、PBRSに使える品質になった。
- `v4_phi_v2b_lam003` は no-PBRS v3 より良いが、旧 `v2 PBRS-v1 best` には届かなかった。
- `v5_phi_v2b_lam005_5m` は `lambda=0.05 -> 0.00`、5M stepで実行中。

現時点の採用判断:

| artifact | 判断 |
|---|---|
| `decks/Alakazam/models/value_phi_v2_all_pretrain_calibrated.pt` | Phi v2採用候補 |
| `decks/Alakazam/models/soft_ppo_human_v4_phi_v2b_short/soft_ppo_latest.pt` | 保持。v3 no-PBRSより良いがchampionではない |
| `decks/Alakazam/models/soft_ppo_human_v4_phi_v2b_short/soft_ppo_best.pt` | 不採用。内部40戦評価のノイズで選ばれた可能性が高い |
| `soft_ppo_human_v5_phi_v2b_lam005_5m` | 実行中。v4より強いPBRSで検証中 |

---

## 目的と仮説

PBRSで使うポテンシャル `Phi(s)` は、PPOに中間報酬を与えるが、低品質だと方策を
誤誘導する。従来の `Phi v1` はMSEで `[-1, 1]` の終端勝敗を直接回帰しており、
出力が `[-1, 1]` を超えるため、`gamma * Phi(s') - Phi(s)` の外れ値が出やすい。

今回の仮説:

1. 人間上位ログからより良い `Phi` を作れば、序盤の価値差分がPPOを安定して誘導する。
2. `Phi=2*sigmoid(logit)-1` にbounded化すれば、PBRS差分の外れ値を抑えられる。
3. `all-deck pretrain -> Alakazam fine-tune` も試すが、採用基準はoverall AUCではなく
   `turn1-4 AUC` と `DeltaPhi品質` とする。

---

## 実装内容

### Phi v2 model/training

変更点:

- `ModelConfig.value_output` を追加。
  - `raw`: 既存checkpoint互換。
  - `prob`: `Phi = 2 * sigmoid(logit) - 1`。
- `ModelConfig.value_temperature` / `value_bias` を追加。
  - 校正済みcheckpointで `(logit + bias) / temperature` を適用。
- `forward(..., return_value_raw=True)` を追加。
  - BCE学習やtemperature calibrationでraw logitを取得する。
- `TrainConfig.value_loss_type = mse | bce` を追加。
  - `bce` では `-1 -> 0`, `0 -> 0.5`, `1 -> 1` に変換し、
    `binary_cross_entropy_with_logits` で学習。
- `scripts/train_human_bc.py` に `--init` / `--run-name` を追加。
  - v2b fine-tuneでpretrain済みPhiを初期重みにできる。
- `scripts/eval_phi.py` を追加。
  - AUC / Brier / ECE / turn帯別 / range / DeltaPhi分布をJSON+Markdown出力。
- `scripts/calibrate_phi.py` を追加。
  - validation split上でtemperature/biasを最適化し、校正済みcheckpointを保存。

主なconfig:

| config | 役割 |
|---|---|
| `configs/value_phi_v2_alakazam.yaml` | AlakazamログのみでPhi v2学習 |
| `configs/value_phi_v2_all_pretrain.yaml` | 全デッキログでPhi v2 pretrain |
| `configs/ppo_soft_human_v4_phi_v2b_short.yaml` | lambda `0.03 -> 0.00`, 500k PPO |
| `configs/ppo_soft_human_v5_phi_v2b_lam005_5m.yaml` | lambda `0.05 -> 0.00`, 5M PPO |

---

## Phi評価

同一Alakazam validation splitで評価した。

| model | overall AUC | turn1-4 AUC | Brier | ECE | range | DeltaPhi abs_mean | DeltaPhi p90 | DeltaPhi p99 |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `v1_raw` | 0.8664 | 0.7479 | 0.1421 | 0.0540 | -1.308..1.360 | 0.0940 | 0.2131 | 0.9268 |
| `v2a_alakazam` | 0.8025 | 0.6807 | 0.1700 | 0.0449 | -0.990..0.986 | 0.0828 | 0.1984 | 0.9136 |
| `v2b_pretrain` | 0.8954 | 0.7793 | 0.1261 | 0.0515 | -0.995..0.995 | 0.0828 | 0.1973 | 0.9522 |
| `v2b_finetune` | 0.8265 | 0.7184 | 0.1802 | 0.1241 | -0.998..0.999 | 0.0927 | 0.2462 | 0.9955 |
| `v2b_calibrated` | 0.8954 | 0.7793 | 0.1219 | 0.0121 | -0.994..0.997 | 0.0808 | n/a | 0.9664 |

判断:

- `v2b_pretrain` が最良。
  - `turn1-4 AUC`: `0.7479 -> 0.7793`
  - `Brier`: `0.1421 -> 0.1261`
  - 出力範囲が `[-1, 1]` に収まる。
- `v2a_alakazam` は不採用。
  - DeltaPhiは少し安定したが、肝心の序盤AUCが落ちた。
- `v2b_finetune` は不採用。
  - Alakazam fine-tuneで過学習し、AUC/Brier/ECEが悪化した。
- `v2b_calibrated` をPBRS採用候補とする。
  - 校正でECEが大きく改善し、AUCは維持された。

校正結果:

```text
checkpoint: decks/Alakazam/models/value_phi_v2_all_pretrain_calibrated.pt
temperature = 0.9627
bias        = 0.3852
Brier       = 0.1261 -> 0.1219
ECE         = 0.0515 -> 0.0121
```

成果物:

- `results/value_phi_v1_on_alakazam_metrics.json`
- `results/value_phi_v2_alakazam_metrics.json`
- `results/value_phi_v2_all_pretrain_on_alakazam_metrics.json`
- `results/value_phi_v2_all_to_alakazam_metrics.json`
- `results/value_phi_v2_all_pretrain_calibration.json`
- `results/value_phi_v2_all_pretrain_calibrated_on_alakazam_metrics.json`

---

## PPO評価

### v4: Phi v2b calibrated, lambda 0.03 -> 0.00, 500k

設定:

```text
config: configs/ppo_soft_human_v4_phi_v2b_short.yaml
Phi: decks/Alakazam/models/value_phi_v2_all_pretrain_calibrated.pt
lambda: 0.03 -> 0.00
total_steps: 500,000
KL: 0.10 -> 0.05
```

学習ログ上のbest:

```text
step 400090
internal eval mean winrate = 0.744
```

ただし、内部評価は40戦系でノイズが大きく、外部100戦/相手では再現しなかった。

外部評価:

| model | 平均 | Lucario | Ionos | Dragapult | Abomasnow |
|---|---:|---:|---:|---:|---:|
| `bot_soft_ppo_best` | 73.2% | 80% | 74% | 44% | 95% |
| `human_v1_best` | 72.0% | 77% | 77% | 44% | 90% |
| `human_v2_PBRS-v1_best` | 73.5% | 77% | 76% | 56% | 85% |
| `human_v3_no_PBRS_latest` | 70.0% | 75% | 66% | 57% | 82% |
| `v4_phi_v2b_best` | 63.2% | 71% | 62% | 43% | 77% |
| `v4_phi_v2b_latest` | 72.0% | 82% | 72% | 47% | 87% |

人間ログ一致率:

| model | strict | equiv |
|---|---:|---:|
| `v3_no_PBRS_latest` | 56.2% | 67.9% |
| `v4_phi_v2b_best` | 60.5% | 70.4% |
| `v4_phi_v2b_latest` | 61.9% | 69.5% |

判断:

- `v4_latest` は `v3_no_PBRS_latest` より明確に良い。
  - 勝率: `70.0% -> 72.0%`
  - strict人間一致率: `56.2% -> 61.9%`
- `v4_best` は使わない。
  - 内部評価bestは外部評価で崩れた。
  - 今後もbest選択は内部40戦だけに頼らない。
- champion更新は未達。
  - `human_v2_PBRS-v1_best` の `73.5%` を超えていない。

成果物:

- `decks/Alakazam/models/soft_ppo_human_v4_phi_v2b_short/soft_ppo_best.pt`
- `decks/Alakazam/models/soft_ppo_human_v4_phi_v2b_short/soft_ppo_latest.pt`
- `results/soft_ppo_human_v4_phi_v2b_best_eval.json`
- `results/soft_ppo_human_v4_phi_v2b_latest_eval.json`
- `results/soft_ppo_human_v4_phi_v2b_human_agreement.json`

---

## 現在実行中: v5 lambda 0.05 -> 0.00, 5M

目的:

v4は安定したが、PBRSが少し弱い可能性がある。`lambda=0.05`に上げ、5M stepで
長く減衰させることで、序盤のPhi誘導を強めつつ終盤の分布シフトを抑える。

設定:

```text
config: configs/ppo_soft_human_v5_phi_v2b_lam005_5m.yaml
Phi: decks/Alakazam/models/value_phi_v2_all_pretrain_calibrated.pt
lambda: 0.05 -> 0.00
lambda_decay_steps: 5,000,000
total_steps: 5,000,000
KL: 0.10 -> 0.05 over 5,000,000
save_dir: decks/Alakazam/models/soft_ppo_human_v5_phi_v2b_lam005_5m
```

起動コマンド:

```bash
make soft-ppo-bg DECK=Alakazam \
  CONFIG=configs/ppo_soft_human_v5_phi_v2b_lam005_5m.yaml \
  RUN=soft_ppo_human_v5_phi_v2b_lam005_5m
```

監視:

```bash
tail -f decks/Alakazam/train_soft_ppo-soft_ppo_human_v5_phi_v2b_lam005_5m.log
screen -r ptcg-softppo-Alakazam-soft_ppo_human_v5_phi_v2b_lam005_5m
```

2026-07-09 00:03時点:

```text
step 151261
best internal eval = 0.638 at step 146383
run is active
```

---

## TensorBoard

比較用TensorBoard:

```text
http://127.0.0.1:6006
```

screen:

```bash
screen -r ptcg-tb-compare
```

比較run:

```text
human_v1
human_v2_pbrs_v1
human_v3_no_pbrs
human_v4_phi_v2b_lam003
human_v5_phi_v2b_lam005_5m
```

注意:

- `--samples_per_plugin scalars=0` は使わない。
  - TensorBoard 2.20では「全点表示」ではなく「scalar点を0件保持」になり、
    タグだけ見えてグラフが空になる。
- 現在は `scalars=10000` で起動している。

---

## 次の評価手順

v5が完了したら、best/latestを両方評価する。

```bash
make eval-soft DECK=Alakazam \
  CHECKPOINT=decks/Alakazam/models/soft_ppo_human_v5_phi_v2b_lam005_5m/soft_ppo_best.pt \
  GAMES=100 \
  OUT=results/soft_ppo_human_v5_phi_v2b_lam005_5m_best_eval.json

make eval-soft DECK=Alakazam \
  CHECKPOINT=decks/Alakazam/models/soft_ppo_human_v5_phi_v2b_lam005_5m/soft_ppo_latest.pt \
  GAMES=100 \
  OUT=results/soft_ppo_human_v5_phi_v2b_lam005_5m_latest_eval.json
```

追加で、人間ログ一致率も測る。

採用基準:

1. 外部100戦/相手で `human_v2_PBRS-v1_best` の `73.5%` を超える。
2. `dragapult` が大きく落ちない。
3. `latest` が `best` から大きく崩れない。
4. strict人間一致率が `v4_latest` の `61.9%` 近辺以上を維持する。

---

## 学び

1. `Phi v2` 自体は成功。
   - `v2b_pretrain` は `v1_raw` よりAUC/Brier/序盤AUCで優れる。
   - bounded出力によりPBRS向けの安全性も上がった。
2. Alakazam fine-tuneは現状では逆効果。
   - データ特化で過学習し、校正と序盤AUCが悪化した。
3. PPOのbest選択は内部40戦評価だけでは危険。
   - v4 bestは内部0.744だが外部100戦では0.632。
   - latestの方が外部で強かった。
4. PBRSは効果があるが、係数と減衰設計が重要。
   - v4は安定性を改善したが、champion更新には弱かった。
   - v5で `0.05 -> 0.00` を長く使う検証を行う。

