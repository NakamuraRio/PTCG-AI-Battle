#!/usr/bin/env bash
# HydrapplePathA 教師データ生成: 8並列 × 750戦 = 6,000戦（@legacy9・ε=0.05）
# 各ワーカは自分の out-dir に1シャードだけ書き、後段で HydrapplePathA/ へ集約する。
set -u
cd "$(dirname "$0")/../../.."
mkdir -p decks/HydrapplePathA/logs
# 1ワーカ=1スレッドに固定する。既定のままだと numpy/torch のスレッドプールが
# コア数ぶん立ち、8ワーカで load average 130 超のオーバーサブスクリプションになる
# （実測: 1プロセスあたり 356% CPU）。生成は逐次シミュレーションなので並列化の
# 利得はプロセス並列側にしかない。
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 TORCH_NUM_THREADS=1
for w in 0 1 2 3 4 5 6 7; do
  .venv/bin/python -u scripts/gen_soft_distill_data.py \
    --deck HydrapplePathA --config configs/bc_soft_distill_pathA.yaml \
    --rulebase-dir rulebase --games 750 \
    --opponents @legacy9 --pool configs/opponent_pool.yaml \
    --out-dir "data/expert_soft_v3/_pathA_parts/w${w}" \
    --shard-size 100000 --overwrite \
    > "decks/HydrapplePathA/logs/gen_soft_pathA_w${w}.log" 2>&1 &
done
wait
echo "[gen] 8ワーカ完了"
