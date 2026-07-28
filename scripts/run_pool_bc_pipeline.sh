#!/bin/bash
# 相手プール多デッキ BC の一気通貫パイプライン（H9）。
#   DL完了待ち → subset symlink → v3変換 → BC学習 → ゲート判定
# 2ワーカー並列（GPU0/GPU1）。各デッキは「DLが終わった順」に処理される。
# 要件: docs/相手プール多デッキBC要件.md
set -u
cd /home/nakamura/PTCG-AI-Battle || exit 1

BASE=data/episodes/pokemon-tcg-ai-battle
STATE=${STATE:-.cache/pool_bc_state}
EPOCHS=${EPOCHS:-35}
GATE_GAMES=${GATE_GAMES:-100}
mkdir -p "$STATE"

# DECK|slug|シグネチャカード|追加待ちログ(なければ空)
DECKS=(
  "MarniesGrimmsnarl|marnies_grimmsnarl|マリィのベロバー|"
  "RocketsMewtwo|rockets_mewtwo|ロケット団のタマンチュラ|"
  "MegaKangaskhan|mega_kangaskhan|イシズマイ|mega_kangaskhan_chunk2"
  "Dudunsparce|dudunsparce|ホップのカビゴン|"
  "Archaludon|archaludon|ジュラルドン|"
)

log() { echo "[$(date +%H:%M:%S)] $*"; }

dl_complete() {  # $1=slug — 実ファイルの充足率で判定（ログ文字列に依存しない）
  .venv/bin/python scripts/check_deck_dl.py \
      --submissions-file "$BASE/top100_$1.json" \
      --min-ratio "${MIN_DL_RATIO:-0.99}" --quiet 2>/dev/null
}

process() {  # $1=DECK $2=slug $3=signature $4=gpu
  local DECK=$1 SLUG=$2 SIG=$3 GPU=$4
  mkdir -p "decks/$DECK/logs" "decks/$DECK/models"

  log "$DECK: subset作成"
  .venv/bin/python scripts/make_episode_subset.py \
      --submissions-file "$BASE/top100_$SLUG.json" \
      --out "$BASE/subsets/$SLUG" > "decks/$DECK/logs/subset.log" 2>&1 || {
      log "$DECK: subset FAILED"; return 1; }
  tail -1 "decks/$DECK/logs/subset.log"

  log "$DECK: 変換開始"
  .venv/bin/python -u scripts/convert_episodes.py \
      --episodes-dir "$BASE/subsets/$SLUG" \
      --submissions-file "$BASE/top100_$SLUG.json" \
      --deck-card "$SIG" \
      --out-dir "data/human_replay/$SLUG" --overwrite \
      > "decks/$DECK/logs/convert.log" 2>&1 || {
      log "$DECK: convert FAILED"; return 1; }
  tail -1 "decks/$DECK/logs/convert.log"

  log "$DECK: BC学習開始 (GPU$GPU, epochs=$EPOCHS)"
  CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python -u scripts/train_human_bc.py \
      --deck "$DECK" \
      --expert-glob "data/human_replay/$SLUG/shard_*.pt" \
      --out "decks/$DECK/models/human_bc_v1.pt" \
      --run-name human_bc_v1 --epochs "$EPOCHS" \
      > "decks/$DECK/logs/train_human_bc.log" 2>&1 || {
      log "$DECK: train FAILED"; return 1; }
  grep "best checkpoint" "decks/$DECK/logs/train_human_bc.log" | tail -1

  log "$DECK: ゲート判定"
  .venv/bin/python -u scripts/eval_pool_gate.py \
      --deck "$DECK" --checkpoint "decks/$DECK/models/human_bc_v1.pt" \
      --games "$GATE_GAMES" --out "results/pool_gate_$SLUG.json" \
      > "decks/$DECK/logs/gate.log" 2>&1
  log "$DECK: $(grep -o '"verdict": "[A-Z]*"' "results/pool_gate_$SLUG.json" | tail -1)"
  touch "$STATE/$DECK.done"
}

worker() {
  local GPU=$1
  while :; do
    local picked=""
    for entry in "${DECKS[@]}"; do
      IFS='|' read -r DECK SLUG SIG EXTRA <<< "$entry"
      [ -d "$STATE/$DECK.claimed" ] && continue
      dl_complete "$SLUG" || continue
      mkdir "$STATE/$DECK.claimed" 2>/dev/null || continue   # 原子的に取得
      picked=$entry
      break
    done
    if [ -z "$picked" ]; then
      local remaining=0
      for entry in "${DECKS[@]}"; do
        IFS='|' read -r DECK _ _ _ <<< "$entry"
        [ -d "$STATE/$DECK.claimed" ] || remaining=$((remaining + 1))
      done
      [ "$remaining" -eq 0 ] && { log "worker(GPU$GPU): 残り0 終了"; return 0; }
      sleep 60
      continue
    fi
    IFS='|' read -r DECK SLUG SIG EXTRA <<< "$picked"
    log "worker(GPU$GPU): $DECK 着手"
    process "$DECK" "$SLUG" "$SIG" "$GPU" || log "worker(GPU$GPU): $DECK 失敗"
  done
}

# ワーカーのGPU割り当て（既定=GPU1,GPU0,GPU1,GPU0 の4並列）。
# PPO を止めた状態なら 2枚×各47GB が空くので BC(12MB級モデル) は同居で問題ない。
PIDS=()
for gpu in ${WORKER_GPUS:-1 0 1 0}; do
  worker "$gpu" &
  PIDS+=($!)
  sleep 5   # 同じデッキを同時に見て空回りしないよう起動をずらす
done
wait "${PIDS[@]}"
log "PIPELINE_COMPLETE"
for entry in "${DECKS[@]}"; do
  IFS='|' read -r DECK SLUG _ _ <<< "$entry"
  v=$(grep -o '"verdict": "[A-Z]*"' "results/pool_gate_$SLUG.json" 2>/dev/null | tail -1)
  echo "  $DECK: ${v:-未完了}"
done
