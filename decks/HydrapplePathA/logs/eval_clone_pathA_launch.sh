#!/usr/bin/env bash
# 複製NNの勝率(L3): @legacy9 の9対面 × 各100戦 = 900戦。
# eval_soft_distill.py は逐次実行なので、**対面ごとに1プロセスへ割る**ことで9倍速にする。
# 先後は各対面ループ内の game_index % 2 で決まるため、分割しても1本で回した場合と
# 対面ごとの先後配分は完全に一致する（分割による測定条件の変化なし）。
set -u
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""   # NN推論はCPUで十分・GPU競合回避
GAMES="${1:-100}"
CKPT="${2:-decks/HydrapplePathA/models/bc_soft_distill_pathA.pt}"
TAG="${3:-900}"
mkdir -p "results/pathA_clone_${TAG}"
for opp in mega_lucario ionos dragapult mega_abomasnow bc_archaludon \
           bc_dudunsparce bc_marnies_grimmsnarl bc_mega_kangaskhan bc_rockets_mewtwo; do
  .venv/bin/python -u scripts/eval_soft_distill.py \
    --deck HydrapplePathA --checkpoint "$CKPT" \
    --opponents "$opp" --pool configs/opponent_pool.yaml \
    --games "$GAMES" --out "results/pathA_clone_${TAG}/${opp}.json" \
    > "decks/HydrapplePathA/logs/eval_clone_pathA_${TAG}_${opp}.log" 2>&1 &
done
wait
echo "[eval] 9対面完了"
