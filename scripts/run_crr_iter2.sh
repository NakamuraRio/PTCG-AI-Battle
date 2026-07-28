#!/usr/bin/env bash
# CRR-MC 反復2周目 ＋ 相手プール10体拡張（docs/RL手法選定_3ライン比較要件.md §0 D9-D15）
#
# 前回(v2)からの変更点は2つ:
#   1) 相手プール: ルールベース4種+mirror（5体） → +BC5デッキ（10体）
#      根拠: ルールベース4種は実メタ遭遇シェアの3.4%しかカバーしない
#   2) 基底方策: rbv2_bc_v1(32.5%) → crr_mc_v2(34.2%) ＝ 反復2周目
# 固定するもの: K=6 / N=32 / fork_turn=2 / 教師ロールアウト(rulebase_v2) / 1,200戦
#
# ※ 2変数を同時に変えるためゲインの帰属はできない（ユーザー判断 D9）。
#    ただし評価は従来どおりルールベース4体400戦L1で行うので、
#    種BC 32.5% / CRR-MC v2 34.2% との連続性は保たれる。
#
# 本スクリプトはファイルとして起動すること（プロセス名が script パスになり、
# pgrep -f train_human_bc が自分自身を拾う自己マッチ事故を避けるため）。
set -uo pipefail
cd "$(dirname "$0")/.."

DECK=Dragapult
BASE=decks/${DECK}/models/crr_mc_v2.pt      # 反復2周目の基底方策
RB=decks/${DECK}/rulebase_v2                # 教師（ロールアウト継続・候補プラン1本）
POOL=configs/opponent_pool.yaml
OPPS="mega_lucario,ionos,dragapult,mega_abomasnow,bc_marnies_grimmsnarl,bc_rockets_mewtwo,bc_mega_kangaskhan,bc_dudunsparce,bc_archaludon,mirror"
LABELS=data/rollout_labels/${DECK}/mc_v2
DATASET=data/human_replay/dragapult_mc_v3
CKPT=decks/${DECK}/models/crr_mc_v3.pt
LOG=decks/${DECK}/logs/crr_iter2.log

mkdir -p "$(dirname "$LOG")" results
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }

say "=== CRR-MC 反復2周目 開始 ==="

# --- 1) BC 5デッキの学習完了を待つ（ユーザー要件: 5つ揃ってから） ---
say "BC 5デッキの学習完了を待機中…"
# 注意: `pgrep -fc` はマッチ0件で "0" を出力しつつ exit 1 を返す。
# `$(pgrep -fc ... || echo 0)` と書くと "0\n0" になり整数比較が壊れて無限待機する
# （2026-07-28 に実際に3時間半を空費）。wc -l は常に exit 0 で単一の数を返す。
while true; do
  RUNNING=$(pgrep -f "train_human_bc.py --deck (MarniesGrimmsnarl|RocketsMewtwo|MegaKangaskhan|Dudunsparce|Archaludon)" 2>/dev/null | wc -l)
  [ "$RUNNING" -eq 0 ] && break
  sleep 120
done
say "BC学習プロセスの終了を確認。checkpointの存在を検査:"
for d in MarniesGrimmsnarl RocketsMewtwo MegaKangaskhan Dudunsparce Archaludon; do
  p="decks/$d/models/human_bc_v1.pt"
  if [ -f "$p" ]; then say "  OK   $d ($(stat -c%y "$p" | cut -c1-19))"; else say "  MISS $d → 相手プールから自動除外される"; fi
done

# --- 2) ラベル生成（1,200戦・10体プール・教師ロールアウト） ---
say "--- ラベル生成 1,200戦 / 10体プール / K=6 N=32 ---"
.venv/bin/python -u scripts/gen_rollout_labels.py \
  --deck "$DECK" --policy "$BASE" --device cpu \
  --games 1200 --workers 16 --fork-turn 2 --plans 6 --rollouts 32 --shard-games 25 \
  --rollout-actor teacher --rulebase-dir "$RB" --teacher-plan --record-decisions \
  --opponent-pool "$POOL" --opponents "$OPPS" \
  --out-dir "$LABELS" >> "$LOG" 2>&1
say "ラベル生成 終了 (exit=$?)"

# --- 3) CRRデータセット化（randomプランは除外。前回v2と同一条件） ---
say "--- CRRデータセット構築 ---"
.venv/bin/python -u scripts/build_crr_dataset.py \
  --label-dir "$LABELS" --out-dir "$DATASET" \
  --baseline mean --exclude-kinds random --overwrite >> "$LOG" 2>&1
say "データセット構築 終了 (exit=$?)"

# --- 4) CRR学習（configは前回v2と同一・データだけ差し替え） ---
say "--- CRR-MC v3 学習 ---"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/train_human_bc.py \
  --deck "$DECK" --config configs/crr_mc_dragapult.yaml \
  --expert-glob "${DATASET}/shard_*.pt" --epochs 22 \
  --run-name crr_mc_v3 --out "$CKPT" >> "$LOG" 2>&1
say "学習 終了 (exit=$?)"

# --- 5) 評価: 従来と同じルールベース4体400戦L1（比較の連続性を保つ） ---
say "--- 400戦L1 評価 ---"
.venv/bin/python -u scripts/analyze_battle_logs.py \
  --deck decks/${DECK}/deck.csv --checkpoint "$CKPT" \
  --games 100 --workers 16 \
  --out-json results/battle_analysis_crr_mc_v3_400.json \
  --out-jsonl logs/battle_logs_crr_mc_v3_400.jsonl >> "$LOG" 2>&1
say "評価 終了 (exit=$?)"

# --- 6) D10診断: 後続方策の不整合を実測する ---
# 同一設定で rollout_actor だけ bc(=学習方策が打ち継ぐ) に替えたラベルを100戦分作り、
# 教師継続版とwの分布を比較する。仮説「教師継続だと過大評価される」の検証。
say "--- D10診断: 後続方策 teacher vs bc のw差（各100戦） ---"
.venv/bin/python -u scripts/gen_rollout_labels.py \
  --deck "$DECK" --policy "$BASE" --device cpu \
  --games 100 --workers 12 --fork-turn 2 --plans 6 --rollouts 32 --shard-games 25 \
  --rollout-actor bc --teacher-plan --rulebase-dir "$RB" --record-decisions \
  --opponent-pool "$POOL" --opponents "$OPPS" \
  --out-dir data/rollout_labels/${DECK}/diag_selfcont --overwrite >> "$LOG" 2>&1
say "診断ラベル 終了 (exit=$?)"

say "=== CRR-MC 反復2周目 完了 ==="
