#!/usr/bin/env bash
# CRR-MC 反復2周目 — 改善版の下流処理（条件B/C）＋ 全条件の二土俵評価
#
# run_crr_iter2.sh（走行中）が生成するラベルを共有し、下流だけを変えて比較する。
#   条件A: min-spread 0.0 / β=3.0   ← run_crr_iter2.sh 側が作る（対照）
#   条件B: min-spread 0.10 / β=3.0  ← 低信号fork(全体の42%)を除外
#   条件C: min-spread 0.10 / β=6.0  ← 重み温度を上げる
#
# 2026-07-28 の設計監査で見つかった欠陥への対処:
#   欠陥①「訓練10体・評価4体」→ 全条件を **4体400戦L1** と **9体900戦** の両方で測る
#   欠陥②「低信号fork 42%がCRR重み1で無差別模倣される」→ --min-spread 0.10
#   欠陥③「β=3.0 が未調整」→ β=3/6 を比較
#
# 注意: βを複数試して評価で最良を選ぶと選択バイアスが乗る。報告時は全条件の
#       数値を併記し、最良値は上振れを含むものとして扱うこと。
set -uo pipefail
cd "$(dirname "$0")/.."

DECK=Dragapult
LABELS=data/rollout_labels/${DECK}/mc_v2
POOL=configs/opponent_pool.yaml
EVAL10="mega_lucario ionos dragapult mega_abomasnow bc_archaludon bc_dudunsparce bc_marnies_grimmsnarl bc_mega_kangaskhan bc_rockets_mewtwo"
LOG=decks/${DECK}/logs/crr_iter2b.log

mkdir -p "$(dirname "$LOG")" results
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }

say "=== 改善版下流処理 開始 ==="

# --- 1) ラベル生成の完走を待つ（48/48ブロック） ---
say "ラベル生成の完走を待機中…"
while true; do
  DONE=$(.venv/bin/python -c "
import json,sys
try: print(json.load(open('$LABELS/manifest.json')).get('blocks_done',0))
except Exception: print(0)" 2>/dev/null)
  [ "${DONE:-0}" -ge 48 ] && break
  sleep 180
done
say "ラベル生成 完走を確認 (blocks_done=$DONE)"

# --- 2) 条件B/C 用のデータセット（低信号fork除外） ---
DSB=data/human_replay/dragapult_mc_v3b
say "--- データセット構築 B: min-spread 0.10 ---"
.venv/bin/python -u scripts/build_crr_dataset.py \
  --label-dir "$LABELS" --out-dir "$DSB" \
  --baseline mean --exclude-kinds random --min-spread 0.10 --overwrite >> "$LOG" 2>&1
say "構築B 終了 (exit=$?)"

# --- 3) 条件B/C の学習（GPU1。条件AはGPU0で並行） ---
for B in 3.0 6.0; do
  TAG=$(echo "$B" | tr -d '.')
  CKPT=decks/${DECK}/models/crr_mc_v3b_beta${TAG}.pt
  say "--- 学習: min-spread0.10 / beta=$B ---"
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u scripts/train_human_bc.py \
    --deck "$DECK" --config configs/crr_mc_dragapult.yaml \
    --expert-glob "${DSB}/shard_*.pt" --epochs 22 --crr-beta "$B" \
    --run-name "crr_mc_v3b_beta${TAG}" --out "$CKPT" >> "$LOG" 2>&1
  say "学習 beta=$B 終了 (exit=$?)"
done

# --- 4) 全条件を二土俵で評価 ---
# 4体400戦L1 = 過去値（種BC 32.5% / CRR-MC v2 34.2%）との連続性
# 9体900戦   = 訓練プールと一致した実力（BC相手にも強くなったかを見る）
say "--- 全条件の評価 ---"
for M in crr_mc_v3 crr_mc_v3b_beta30 crr_mc_v3b_beta60; do
  P=decks/${DECK}/models/${M}.pt
  if [ ! -f "$P" ]; then say "  skip $M (未生成)"; continue; fi
  say "  [$M] 4体400戦L1"
  .venv/bin/python -u scripts/analyze_battle_logs.py \
    --deck decks/${DECK}/deck.csv --checkpoint "$P" --games 100 --workers 12 \
    --out-json "results/battle_analysis_${M}_400.json" \
    --out-jsonl "logs/battle_logs_${M}_400.jsonl" >> "$LOG" 2>&1
  say "  [$M] 9体900戦"
  .venv/bin/python -u scripts/analyze_battle_logs.py \
    --deck decks/${DECK}/deck.csv --checkpoint "$P" --games 100 --workers 12 \
    --opponent-pool "$POOL" --opponents $EVAL10 \
    --out-json "results/battle_analysis_${M}_pool900.json" \
    --out-jsonl "logs/battle_logs_${M}_pool900.jsonl" >> "$LOG" 2>&1
done

# 比較のため種BCとCRR-MC v2も9体で測る（過去モデルの実力を同じ土俵に載せる）
for M in rbv2_bc_v1 crr_mc_v2; do
  say "  [$M] 9体900戦（参照）"
  .venv/bin/python -u scripts/analyze_battle_logs.py \
    --deck decks/${DECK}/deck.csv --checkpoint "decks/${DECK}/models/${M}.pt" \
    --games 100 --workers 12 --opponent-pool "$POOL" --opponents $EVAL10 \
    --out-json "results/battle_analysis_${M}_pool900.json" \
    --out-jsonl "logs/battle_logs_${M}_pool900.jsonl" >> "$LOG" 2>&1
done

say "=== 改善版下流処理 完了 ==="
