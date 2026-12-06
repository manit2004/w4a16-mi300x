#!/usr/bin/env bash
# Online serving benchmark: vllm serve + vllm bench serve (random prompts), stock vs plugin.
#   ./serve_bench.sh MODEL_DIR TAG PLUGIN(0|1) "1 4 16 64" [extra vllm serve args...]
# Env: IN_LEN, OUT_LEN, PORT, BENCH_EXTRA (extra bench args, e.g. --save-detailed).
# Results: serve_results/TAG_p{PLUGIN}_c{C}.json, server log serve_results/TAG_p{PLUGIN}_server.log
set -u
MODEL=$1; TAG=$2; PLUGIN=$3; CONCS=$4; shift 4
HERE=$(cd "$(dirname "$0")" && pwd); OUT=$HERE/serve_results; mkdir -p "$OUT"
RUN=${VLLM_RUN:-/workspace/vllm_env/run.sh}  # wrapper that sets the venv/env; any "python"-like launcher works
IN=${IN_LEN:-1024}; OUTLEN=${OUT_LEN:-256}; PORT=${PORT:-8011}
export W4A16_HIP_PLUGIN=$PLUGIN
LOG=$OUT/${TAG}_p${PLUGIN}_server.log
$RUN -m vllm.entrypoints.cli.main serve "$MODEL" --port $PORT --dtype float16 --max-model-len 4096 \
  --gpu-memory-utilization 0.85 --no-enable-extensible-kv-cache "$@" > "$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; sleep 5; pkill -9 -P $SRV 2>/dev/null' EXIT
for i in $(seq 1 360); do  # up to 30 min (first start compiles + tunes)
  curl -sf localhost:$PORT/health >/dev/null && break
  kill -0 $SRV 2>/dev/null || { echo "server died"; tail -20 "$LOG"; exit 1; }
  sleep 5
done
curl -sf localhost:$PORT/health >/dev/null || { echo "server not ready"; exit 1; }
grep -E "Model loading took|GPU KV cache size|Maximum concurrency" "$LOG" | sed 's/.*INFO [0-9-]* [0-9:]* //' | head -3
for C in $CONCS; do
  N=$(( C * 8 > 32 ? C * 8 : 32 ))
  $RUN -m vllm.entrypoints.cli.main bench serve --backend vllm --model "$MODEL" --port $PORT \
    --dataset-name random --random-input-len $IN --random-output-len $OUTLEN --ignore-eos \
    --num-prompts $N --max-concurrency $C --num-warmups $C --seed 0 \
    --percentile-metrics ttft,tpot,itl --metric-percentiles 50,99 ${BENCH_EXTRA:-} \
    --save-result --result-dir "$OUT" --result-filename "${TAG}_p${PLUGIN}_c${C}.json" > "$OUT/${TAG}_p${PLUGIN}_c${C}.log" 2>&1
  python3 -c "
import json; r=json.load(open('$OUT/${TAG}_p${PLUGIN}_c${C}.json'))
print(f\"$TAG plugin=$PLUGIN conc=$C: out tok/s {r['output_throughput']:.0f}  TTFT p50 {r['median_ttft_ms']:.0f} ms  TPOT p50 {r['median_tpot_ms']:.2f} ms  ITL p99 {r['p99_itl_ms']:.1f} ms  ok {r['completed']}/$N\")" \
  || { echo "bench failed C=$C"; tail -5 "$OUT/${TAG}_p${PLUGIN}_c${C}.log"; }
done
