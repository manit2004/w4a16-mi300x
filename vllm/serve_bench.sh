#!/usr/bin/env bash
# Online serving benchmark: vllm serve + vllm bench serve (random prompts), stock vs plugin.
#   ./serve_bench.sh MODEL_DIR TAG PLUGIN(0|1) "1 4 16 64" [extra vllm serve args...]
# Results: serve_results/TAG_p{PLUGIN}_c{C}.json, server log serve_results/TAG_p{PLUGIN}_server.log
# Optional env (defaults reproduce the FINDINGS.md section 11 runs):
#   IN_LEN=1024 OUT_LEN=256 DTYPE=float16 GPU_UTIL=0.85 SEED=0 PORT=8011
#   VLLM_RUN=/workspace/vllm_env/run.sh (python launcher for the vLLM venv)
#   WARMUPS      warmup requests per concurrency level (default: C)
#   NUM_PROMPTS  prompts per level, one per entry of the concurrency list (default: max(8*C, 32))
#   BENCH_EXTRA  extra bench args, e.g. --save-detailed
set -u
MODEL=$1; TAG=$2; PLUGIN=$3; CONCS=$4; shift 4
HERE=$(cd "$(dirname "$0")" && pwd); OUT=$HERE/serve_results; mkdir -p "$OUT"
RUN=${VLLM_RUN:-/workspace/vllm_env/run.sh}
IN=${IN_LEN:-1024}; OUTLEN=${OUT_LEN:-256}; PORT=${PORT:-8011}
DTYPE=${DTYPE:-float16}; GPU_UTIL=${GPU_UTIL:-0.85}; SEED=${SEED:-0}
read -r -a CONC_ARR <<< "$CONCS"
read -r -a NP_ARR <<< "${NUM_PROMPTS:-}"
if [ ${#NP_ARR[@]} -gt 0 ] && [ ${#NP_ARR[@]} -ne ${#CONC_ARR[@]} ]; then
  echo "NUM_PROMPTS has ${#NP_ARR[@]} entries, concurrency list has ${#CONC_ARR[@]}"; exit 1
fi
export W4A16_HIP_PLUGIN=$PLUGIN
LOG=$OUT/${TAG}_p${PLUGIN}_server.log
$RUN -m vllm.entrypoints.cli.main serve "$MODEL" --port $PORT --dtype $DTYPE --max-model-len 4096 \
  --gpu-memory-utilization $GPU_UTIL --no-enable-extensible-kv-cache "$@" > "$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; sleep 5; pkill -9 -P $SRV 2>/dev/null' EXIT
for i in $(seq 1 360); do  # up to 30 min (first start compiles + tunes)
  curl -sf localhost:$PORT/health >/dev/null && break
  kill -0 $SRV 2>/dev/null || { echo "server died"; tail -20 "$LOG"; exit 1; }
  sleep 5
done
curl -sf localhost:$PORT/health >/dev/null || { echo "server not ready"; exit 1; }
grep -E "Model loading took|GPU KV cache size|Maximum concurrency" "$LOG" | sed 's/.*INFO [0-9-]* [0-9:]* //' | head -3
for idx in "${!CONC_ARR[@]}"; do
  C=${CONC_ARR[$idx]}
  N=${NP_ARR[$idx]:-$(( C * 8 > 32 ? C * 8 : 32 ))}
  W=${WARMUPS:-$C}
  $RUN -m vllm.entrypoints.cli.main bench serve --backend vllm --model "$MODEL" --port $PORT \
    --dataset-name random --random-input-len $IN --random-output-len $OUTLEN --ignore-eos \
    --num-prompts $N --max-concurrency $C --num-warmups $W --seed $SEED \
    --percentile-metrics ttft,tpot,itl --metric-percentiles 50,99 ${BENCH_EXTRA:-} \
    --save-result --result-dir "$OUT" --result-filename "${TAG}_p${PLUGIN}_c${C}.json" > "$OUT/${TAG}_p${PLUGIN}_c${C}.log" 2>&1
  python3 -c "
import json; r=json.load(open('$OUT/${TAG}_p${PLUGIN}_c${C}.json'))
print(f\"$TAG plugin=$PLUGIN conc=$C: out tok/s {r['output_throughput']:.0f}  TTFT p50 {r['median_ttft_ms']:.0f} ms  TPOT p50 {r['median_tpot_ms']:.2f} ms  ITL p99 {r['p99_itl_ms']:.1f} ms  ok {r['completed']}/$N\")" \
  || { echo "bench failed C=$C"; tail -5 "$OUT/${TAG}_p${PLUGIN}_c${C}.log"; }
done
