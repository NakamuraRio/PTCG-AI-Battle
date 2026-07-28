#!/usr/bin/env bash
# ライン① DAgger ループ（docs/RL手法選定_3ライン比較要件.md §3ライン①）
#
# 各反復:
#   1) 現方策でロールインし、教師(rulebase_v2)でラベル付けした軌跡を生成
#      → 「学習方策が実際に訪れる状態」での正解を得る（純BCに欠けているもの）
#   2) base + 全反復分を集約して BC を再学習（標準DAggerのデータ集約）
#   3) 100戦でコンボKPI＋勝率を評価
#
# 2026-07-26 の蒸留ループ崩壊(Gate-S2 FAIL L1 16.75%)の死因は
# 「ε=0 かつ教師ロールイン」で状態分布が狭まったこと。本ループは --p-teacher 0.0 で
# 実行手を学習方策に委ねることでその処方を当てる。
#
# 使い方: bash scripts/run_dagger_loop.sh [反復数] [1反復のゲーム数] [ワーカ数]
set -euo pipefail
cd "$(dirname "$0")/.."

ITERS="${1:-3}"
GAMES="${2:-3000}"
WORKERS="${3:-8}"
DECK=Dragapult
RB=decks/${DECK}/rulebase_v2
SEED_CKPT=decks/${DECK}/models/rbv2_bc_v1.pt
# base + dag* を1つのglobで拾うための命名規約（load_human_samples は stdlib glob）
GLOB='data/human_replay/dragapult_rbv2_*/shard_*.pt'
LOG=decks/${DECK}/logs/dagger_loop.log

mkdir -p "$(dirname "$LOG")" results
echo "=== DAgger loop start $(date -u +%FT%TZ) iters=$ITERS games=$GAMES workers=$WORKERS ===" | tee -a "$LOG"

CUR="$SEED_CKPT"
for k in $(seq 1 "$ITERS"); do
  OUT_DATA="data/human_replay/dragapult_rbv2_dag${k}"
  OUT_CKPT="decks/${DECK}/models/dagger_v${k}.pt"

  echo "--- [iter $k] 生成: rollin=$CUR ---" | tee -a "$LOG"
  rm -rf "$OUT_DATA"
  .venv/bin/python -u scripts/gen_expert_v3.py \
    --deck "$DECK" --rulebase-dir "$RB" \
    --games "$GAMES" --workers "$WORKERS" --epsilon 0.05 \
    --rollin-policy "$CUR" --p-teacher 0.0 --rollin-device cpu \
    --seed $((100 + k)) --out "$OUT_DATA" 2>&1 | tee -a "$LOG"

  echo "--- [iter $k] 学習: glob=$GLOB ---" | tee -a "$LOG"
  # 標準DAgger: 全反復のデータを集約して新規学習（前段重みからの継続はしない）
  .venv/bin/python -u scripts/train_human_bc.py \
    --deck "$DECK" --config configs/human_bc_v1.yaml \
    --expert-glob "$GLOB" --epochs 22 \
    --run-name "dagger_v${k}" --out "$OUT_CKPT" 2>&1 | tee -a "$LOG"

  echo "--- [iter $k] 評価: 100戦 KPI ---" | tee -a "$LOG"
  .venv/bin/python -u scripts/analyze_battle_logs.py \
    --deck decks/${DECK}/deck.csv --checkpoint "$OUT_CKPT" \
    --games 25 --workers "$WORKERS" \
    --out-json "results/battle_analysis_dagger_v${k}.json" \
    --out-jsonl "logs/battle_logs_dagger_v${k}.jsonl" 2>&1 | tee -a "$LOG"

  CUR="$OUT_CKPT"
  echo "=== [iter $k] 完了 $(date -u +%FT%TZ) ckpt=$OUT_CKPT ===" | tee -a "$LOG"
done
echo "=== DAgger loop done $(date -u +%FT%TZ) ===" | tee -a "$LOG"
