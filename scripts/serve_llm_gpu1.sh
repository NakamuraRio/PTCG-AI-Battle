#!/usr/bin/env bash
# GPU1で vLLM (Qwen3.6-27B-FP8, port 8001) を起動する。
#
# 2026-07-27のNVIDIAドライバ不整合（カーネル595.71.05 vs lib 595.84、
# nvidia-smi/NVML死亡・CUDA自体は生存）に対する回避策を全て内蔵:
#   1. .venv-vllm/…/sitecustomize.py  … vLLMのプラットフォーム検出を
#      NonNvmlCudaPlatform（Jetson用NVML不要実装）へ誘導（設置済み）
#   2. LD_LIBRARY_PATH に無効な libnvidia-ml.so.1 を置き NVMLを「不在」化
#      → PyTorchのOOMレポート経路の nvmlInit assert 死を回避（不在なら
#         正規のOOMメッセージにフォールバックする設計を利用）
#   3. VLLM_USE_FLASHINFER_SAMPLER=0 … flashinfer JITビルド失敗
#      （CUDAコンパイラ/ヘッダ不整合）を回避し純torchサンプラを使用
#   4. --enforce-eager … cudagraphプロファイリングの一時メモリ(~19GiB)による
#      OOMを回避（重み28GiB + KV 13GiBは収まる。生成は~14tok/sに低下）
# ドライバとライブラリの整合が回復したら 1,2,3,4 とも撤去してよい。
#
# 使い方:
#   screen -dmS ptcg-vllm-b bash -c "scripts/serve_llm_gpu1.sh > logs/vllm_b_gpu1.log 2>&1"
#   curl -s http://127.0.0.1:8001/health   # 200でREADY（起動~1分）
set -euo pipefail
cd "$(dirname "$0")/.."

NO_NVML_DIR=".cache/no_nvml"
mkdir -p "$NO_NVML_DIR"
printf 'INVALID' > "$NO_NVML_DIR/libnvidia-ml.so.1"

LD_LIBRARY_PATH="$PWD/$NO_NVML_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
VLLM_USE_FLASHINFER_SAMPLER=0 \
CUDA_VISIBLE_DEVICES=1 \
CUDA_HOME="$PWD/.venv-vllm/lib/python3.13/site-packages/nvidia/cu13" \
PATH="$PWD/.venv-vllm/lib/python3.13/site-packages/nvidia/cu13/bin:$PATH" \
exec .venv-vllm/bin/vllm serve Qwen/Qwen3.6-27B-FP8 --port 8001 \
    --tensor-parallel-size 1 --max-model-len "${MAXLEN:-16384}" \
    --gpu-memory-utilization "${GPUUTIL:-0.88}" --enforce-eager \
    --max-num-seqs "${MAXSEQS:-32}" \
    --enable-prefix-caching \
    --structured-outputs-config.reasoning_parser qwen3 \
    --limit-mm-per-prompt '{"image":0,"video":0}'
