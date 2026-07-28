#!/usr/bin/env bash
# ライン③ Expert Iteration（探索→蒸留→再探索）
# docs/RL手法選定_3ライン比較要件.md §3ライン③
#
# 1) MC実測ラベルから葉価値（ランキング葉）を学習
#    ※ 7/25の天井(Gate-S1 42.25%)の死因は「葉の教師がBCロールアウト由来＝BCが
#      知らない良い継続を評価できない自己参照限界」。本ループはラベルを
#      **教師ロールアウト**で作り直しているのでその限界を外す。
# 2) 探索(turn-search)の実力を測る
# 3) 探索を教師に、**現方策でロールインして**蒸留（7/26のGate-S2 FAILの処方）
# 4) 蒸留後の素の方策を評価（提出可能なのはこちら＝探索は推論コストが重い）
#
# 使い方: bash scripts/run_exit_loop.sh [ラベルdir] [反復数]
set -euo pipefail
cd "$(dirname "$0")/.."

LABELS="${1:-data/rollout_labels/Dragapult/mc_v1}"
ITERS="${2:-1}"
DECK=Dragapult
RB=decks/${DECK}/rulebase_v2
SEED_CKPT=decks/${DECK}/models/rbv2_bc_v1.pt
WORKERS="${3:-8}"
LOG=decks/${DECK}/logs/exit_loop.log

mkdir -p "$(dirname "$LOG")" results
echo "=== ExIt loop start $(date -u +%FT%TZ) labels=$LABELS iters=$ITERS ===" | tee -a "$LOG"

CUR="$SEED_CKPT"
for k in $(seq 1 "$ITERS"); do
  RANK=decks/${DECK}/models/leaf_rank_mc_v${k}.pt
  DIST_DATA=data/human_replay/dragapult_exit_v${k}
  OUT_CKPT=decks/${DECK}/models/exit_v${k}.pt

  echo "--- [iter $k] 葉価値の学習（MC実測ラベル） ---" | tee -a "$LOG"
  .venv/bin/python -u scripts/train_pairwise_value.py \
    --deck "$DECK" --labels-dir "$LABELS" --init "$CUR" \
    --epochs 12 --min-rollouts 8 --device auto --out "$RANK" 2>&1 | tee -a "$LOG"

  echo "--- [iter $k] 探索の実力測定（100戦） ---" | tee -a "$LOG"
  .venv/bin/python -u scripts/eval_turn_search.py \
    --deck "$DECK" --policy "$CUR" --leaf rank --rank "$RANK" \
    --leaf-eval turn-end --early-bc-turns 2 \
    --games 25 --workers "$WORKERS" --device cpu \
    --out "results/exit_search_v${k}.json" 2>&1 | tee -a "$LOG"

  echo "--- [iter $k] 探索教師を現方策ロールインで蒸留 ---" | tee -a "$LOG"
  rm -rf "$DIST_DATA"
  .venv/bin/python -u scripts/gen_expert_v3.py \
    --deck "$DECK" --teacher turn-search --policy "$CUR" --rank "$RANK" \
    --early-bc-turns 2 --games 400 --workers "$WORKERS" \
    --epsilon 0.05 --rollin-policy "$CUR" --p-teacher 0.0 \
    --seed $((200 + k)) --out "$DIST_DATA" 2>&1 | tee -a "$LOG"

  echo "--- [iter $k] 蒸留BC（種データ＋探索教師データを集約） ---" | tee -a "$LOG"
  .venv/bin/python -u scripts/train_human_bc.py \
    --deck "$DECK" --config configs/human_bc_v1.yaml \
    --expert-glob "data/human_replay/dragapult_exit_v${k}/shard_*.pt" \
    --epochs 22 --init "$CUR" \
    --run-name "exit_v${k}" --out "$OUT_CKPT" 2>&1 | tee -a "$LOG"

  echo "--- [iter $k] 蒸留後の素の方策を評価（100戦 KPI） ---" | tee -a "$LOG"
  .venv/bin/python -u scripts/analyze_battle_logs.py \
    --deck decks/${DECK}/deck.csv --checkpoint "$OUT_CKPT" \
    --games 25 --workers "$WORKERS" \
    --out-json "results/battle_analysis_exit_v${k}.json" \
    --out-jsonl "logs/battle_logs_exit_v${k}.jsonl" 2>&1 | tee -a "$LOG"

  CUR="$OUT_CKPT"
  echo "=== [iter $k] 完了 $(date -u +%FT%TZ) ===" | tee -a "$LOG"
done
echo "=== ExIt loop done $(date -u +%FT%TZ) ===" | tee -a "$LOG"
