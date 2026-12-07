#!/usr/bin/env bash
# Step 0a of docs/MI300X_TUNING_PLAN.md (h100-compare branch): the MI300X counterpart of profile_h100.sh.
#   ./profile_mi300x.sh MODEL_DIR TAG PLUGIN(0|1) "1 16 64" [extra vllm serve args...]
# Same server flags and workload as serve_bench.sh / profile_h100.sh (1024 in / 256 out, seed 0,
# --max-num-batched-tokens 16384), PROMPTS_PER_C x C prompts per level (min 8). The whole server runs under
# rocprofv3 --kernel-trace (no capture-range API on ROCm); levels are separated by SLEEP seconds of idle GPU
# and split apart by profile_summary_rocm.py, which also writes profiles/TAG_summary.json.
set -u
MODEL=$1; TAG=$2; PLUGIN=$3; CONCS=$4; shift 4
HERE=$(cd "$(dirname "$0")" && pwd); OUT=$HERE/profiles; mkdir -p "$OUT"
RUN=${VLLM_RUN:-/workspace/vllm_env/run.sh}
PROF=${ROCPROF:-/root/vllm_env/bin/rocprofv3}
PORT=${PORT:-8011}; PPC=${PROMPTS_PER_C:-2}; SLEEP=${SLEEP:-15}
export W4A16_HIP_PLUGIN=$PLUGIN
LOG=$OUT/${TAG}_server.log
rm -rf "$OUT/${TAG}_trace"
$PROF --kernel-trace --output-format csv -d "$OUT/${TAG}_trace" -o kt -- \
  $RUN -m vllm.entrypoints.cli.main serve "$MODEL" --port $PORT --dtype float16 --max-model-len 4096 \
  --gpu-memory-utilization 0.85 --no-enable-extensible-kv-cache --max-num-batched-tokens 16384 "$@" > "$LOG" 2>&1 &
SRV=$!
trap 'kill -INT $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT
for i in $(seq 1 360); do
  curl -sf localhost:$PORT/health >/dev/null && break
  kill -0 $SRV 2>/dev/null || { echo "server died"; tail -20 "$LOG"; exit 1; }
  sleep 5
done
curl -sf localhost:$PORT/health >/dev/null || { echo "server not ready"; exit 1; }
for C in $CONCS; do
  sleep $SLEEP
  N=$(( C * PPC > 8 ? C * PPC : 8 ))
  $RUN -m vllm.entrypoints.cli.main bench serve --backend vllm --model "$MODEL" --port $PORT \
    --dataset-name random --random-input-len 1024 --random-output-len 256 --ignore-eos \
    --num-prompts $N --max-concurrency $C --num-warmups $C --seed 0 \
    --save-result --result-dir "$OUT" --result-filename "${TAG}_c${C}.json" > "$OUT/${TAG}_c${C}.log" 2>&1
  python3 -c "import json; r=json.load(open('$OUT/${TAG}_c${C}.json')); print('$TAG c=$C: out tok/s %.0f (profiled), TPOT p50 %.2f ms' % (r['output_throughput'], r['median_tpot_ms']))"
done
sleep 5
kill -INT $SRV 2>/dev/null; wait $SRV 2>/dev/null; trap - EXIT
/root/vllm_env/bin/python "$HERE/profile_summary_rocm.py" "$OUT/${TAG}_trace" "$CONCS" "$OUT/${TAG}_summary.json"
