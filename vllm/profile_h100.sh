#!/usr/bin/env bash
# Step 0b of docs/MI300X_TUNING_PLAN.md: where an H100 decode step's time goes, under serving load.
#   ./profile_h100.sh MODEL_DIR TAG "1 16 64" [extra vllm serve args...]
# Same server flags and workload as serve_bench.sh (1024 in / 256 out, seed 0), fewer prompts per level
# (PROMPTS_PER_C x C, min 8), with the server under nsys. vllm bench serve --profile starts/stops the CUDA
# profiler around each level's requests (after its warm-ups), so each level is one nsys report:
# profiles/TAG_c{C}.nsys-rep, exported to .sqlite and summarized with profile_summary.py at the end.
set -u
MODEL=$1; TAG=$2; CONCS=$3; shift 3
HERE=$(cd "$(dirname "$0")" && pwd); OUT=$HERE/profiles; mkdir -p "$OUT"
RUN=${VLLM_RUN:-/workspace/vllm_env/run.sh}
PORT=${PORT:-8011}; PPC=${PROMPTS_PER_C:-2}
LOG=$OUT/${TAG}_server.log
nsys profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=repeat \
  --sample=none --cpuctxsw=none -o "$OUT/${TAG}_range" -f true \
  $RUN -m vllm.entrypoints.cli.main serve "$MODEL" --port $PORT --dtype float16 --max-model-len 4096 \
  --gpu-memory-utilization 0.85 --no-enable-extensible-kv-cache --max-num-batched-tokens 16384 \
  --profiler-config '{"profiler": "cuda"}' "$@" > "$LOG" 2>&1 &
SRV=$!
trap 'kill -INT $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT  # nsys writes the reports when it exits
for i in $(seq 1 360); do
  curl -sf localhost:$PORT/health >/dev/null && break
  kill -0 $SRV 2>/dev/null || { echo "server died"; tail -20 "$LOG"; exit 1; }
  sleep 5
done
curl -sf localhost:$PORT/health >/dev/null || { echo "server not ready"; exit 1; }
for C in $CONCS; do
  N=$(( C * PPC > 8 ? C * PPC : 8 ))
  $RUN -m vllm.entrypoints.cli.main bench serve --backend vllm --model "$MODEL" --port $PORT \
    --dataset-name random --random-input-len 1024 --random-output-len 256 --ignore-eos \
    --num-prompts $N --max-concurrency $C --num-warmups $C --seed 0 --profile \
    --save-result --result-dir "$OUT" --result-filename "${TAG}_c${C}.json" > "$OUT/${TAG}_c${C}.log" 2>&1
  python3 -c "import json; r=json.load(open('$OUT/${TAG}_c${C}.json')); print('$TAG c=$C: out tok/s %.0f (profiled), TPOT p50 %.2f ms' % (r['output_throughput'], r['median_tpot_ms']))"
done
# Stop the server: nsys writes one report per profiled range (TAG_range[.N].nsys-rep) on exit.
kill -INT $SRV 2>/dev/null; wait $SRV 2>/dev/null; trap - EXIT
set -- $CONCS
for f in $(ls "$OUT"/${TAG}_range.nsys-rep 2>/dev/null) $(ls "$OUT"/${TAG}_range.[0-9]*.nsys-rep 2>/dev/null | sort -V); do
  mv "$f" "$OUT/${TAG}_c$1.nsys-rep" && nsys export --type sqlite -f true -o "$OUT/${TAG}_c$1.sqlite" "$OUT/${TAG}_c$1.nsys-rep" >/dev/null
  shift
done
python3 "$HERE/profile_summary.py" "$OUT"/${TAG}_c*.sqlite
