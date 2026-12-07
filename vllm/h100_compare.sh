#!/usr/bin/env bash
# Repeats a published H100 vLLM benchmark on this MI300X, so the two can be compared directly.
# Reference: Runcrate, "vLLM on three GPUs: Qwen2.5-7B tokens per second and cost per 1M tokens"
#   (HF forum, 2026-10-26): H100 PCIe 80GB, vLLM 0.11.0, Qwen/Qwen2.5-7B-Instruct bf16,
#   --max-model-len 4096 --gpu-memory-utilization 0.90, vllm bench serve random 512 in / 256 out,
#   --ignore-eos, concurrency 1 8 32 64 with 16 64 192 320 prompts, seed 42, no warmups.
#
#   ./h100_compare.sh [bf16] [awq0] [awq1]     (default: all three)
#     bf16  stock vLLM, Qwen2.5-7B-Instruct bf16   (same model and dtype as the H100 run)
#     awq0  stock vLLM, Qwen2.5-7B-Instruct-AWQ fp16
#     awq1  w4a16 plugin, Qwen2.5-7B-Instruct-AWQ fp16
# Then: python3 h100_compare.py   (table against the published H100 numbers)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
MODELS=${MODELS:-/workspace/models}
export IN_LEN=512 OUT_LEN=256 SEED=42 GPU_UTIL=0.90 WARMUPS=0 NUM_PROMPTS="16 64 192 320"
CONCS="1 8 32 64"
RUNS=${*:-bf16 awq0 awq1}

need() {
  [ -f "$1/config.json" ] && return 0
  echo "missing model: $1"
  echo "  download: huggingface-cli download Qwen/$(basename "$1") --local-dir $1"
  return 1
}

for r in $RUNS; do
  case $r in
    bf16) need "$MODELS/Qwen2.5-7B-Instruct" &&
          DTYPE=bfloat16 "$HERE/serve_bench.sh" "$MODELS/Qwen2.5-7B-Instruct" h100cmp_bf16 0 "$CONCS" ;;
    awq0) need "$MODELS/Qwen2.5-7B-Instruct-AWQ" &&
          DTYPE=float16 "$HERE/serve_bench.sh" "$MODELS/Qwen2.5-7B-Instruct-AWQ" h100cmp_awq 0 "$CONCS" ;;
    awq1) need "$MODELS/Qwen2.5-7B-Instruct-AWQ" &&
          DTYPE=float16 "$HERE/serve_bench.sh" "$MODELS/Qwen2.5-7B-Instruct-AWQ" h100cmp_awq 1 "$CONCS" ;;
    *) echo "unknown run '$r' (use bf16, awq0, awq1)"; exit 1 ;;
  esac
done
python3 "$HERE/h100_compare.py"
