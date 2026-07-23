#!/usr/bin/env bash
# H7 PoC: vLLMレプリカを1枚のGPUで起動する（docs/LLM_PoC要件.md §3.2）。
#   使い方: scripts/serve_llm.sh <gpu_index> <port> [log_path]
# FP8(30.9GB)は48GB1枚に収まるので TP=1 の独立レプリカを2本立てる構成にしている。
# TP=2 は全層でall-reduce同期が入りスケーリングが線形以下になるため採用しない。
set -euo pipefail

GPU="${1:?gpu index required}"
PORT="${2:?port required}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG="${3:-$REPO/logs/vllm_gpu${GPU}.log}"

# Qwen3.5系のハイブリッド線形注意カーネルは nvcc でJITコンパイルされる。
# この機体に /usr/local/cuda は存在しないので pip 同梱の CUDA Toolkit を使う。
CUDA_HOME="$REPO/.venv-vllm/lib/python3.13/site-packages/nvidia/cu13"
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
  echo "nvcc が見つかりません: $CUDA_HOME/bin/nvcc" >&2
  exit 1
fi

mkdir -p "$(dirname "$LOG")"
export CUDA_VISIBLE_DEVICES="$GPU"
export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"

# pip版CUDAはバージョンが混在している（nvcc 13.2 / cuda-runtime 13.0 ヘッダ）。
# flashinfer同梱のCCCLがこの不一致を検出してJITビルドに失敗するため、
# flashinferのサンプラーを使わない。attentionは FLASH_ATTN が選ばれるので影響はない。
export VLLM_USE_FLASHINFER_SAMPLER=0

# このモデルは64層中48層が線形注意(Mamba型)で、**シーケンススロットごとに固定サイズの
# 状態**を確保する。既定の max_num_seqs では状態だけで十数GBを食いKV確保前にOOMする。
# MAXSEQS で同時実行数を絞ること（1レプリカあたりの実効並列度もこの値が上限）。

exec "$REPO/.venv-vllm/bin/vllm" serve "${VLLM_MODEL:-Qwen/Qwen3.6-27B-FP8}" \
  --port "$PORT" \
  --tensor-parallel-size 1 \
  --max-model-len "${MAXLEN:-16384}" \
  --max-num-seqs "${MAXSEQS:-32}" \
  --gpu-memory-utilization "${GPUUTIL:-0.92}" \
  --structured-outputs-config.reasoning_parser qwen3 \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  >>"$LOG" 2>&1
