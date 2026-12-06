#!/usr/bin/env bash
# Collect hardware counters for the AITER W4A16 main kernel on one shape.
# usage: ./counters.sh "L70B gate_up" 1 [kernel-name-substring]
set -euo pipefail
SHAPE="${1:-L70B gate_up}"; M="${2:-1}"; KSUB="${3:-_gemm_a16w4_kernel}"; shift $(( $# < 3 ? $# : 3 )); EXTRA="$*"
OUT="prof_counters/$(echo "$SHAPE" | tr ' ' '_')_M${M}_$(echo "$KSUB$EXTRA" | tr -c 'A-Za-z0-9' '_')"
rm -rf "$OUT"; mkdir -p "$OUT"
# One counter per run: combining counters in one pass hung under SR-IOV.
COUNTERS="FETCH_SIZE WRITE_SIZE TCC_HIT_sum TCC_MISS_sum SQ_WAVES SQ_INSTS_VALU SQ_INSTS_VMEM_RD SQ_INSTS_MFMA SQ_INSTS_SALU SQ_INSTS_LDS SQ_WAVE_CYCLES SQ_LEVEL_WAVES SQ_ACCUM_PREV_HIRES SQ_BUSY_CYCLES SQ_WAIT_INST_ANY SQ_ACTIVE_INST_VALU GRBM_GUI_ACTIVE VALUBusy MemUnitStalled VALUUtilization"
for C in $COUNTERS; do
  timeout 120 rocprofv3 --pmc $C -f csv -d "$OUT/$C" -o run -- \
    ${PYTHON:-python} "$(dirname "$0")/run_one.py" --shape "$SHAPE" --M "$M" --iters 10 $EXTRA >/dev/null 2>&1 || echo "counter $C failed"
done
/opt/venv/bin/python - "$OUT" "$KSUB" <<'EOF'
import csv, glob, sys, collections
out, ksub = sys.argv[1], sys.argv[2]
vals = collections.defaultdict(list)
for f in glob.glob(f"{out}/*/**/*counter_collection.csv", recursive=True):
    for r in csv.DictReader(open(f)):
        if ksub in r["Kernel_Name"]:
            vals[(r["Dispatch_Id"], r["Counter_Name"])].append(float(r["Counter_Value"]))
per = collections.defaultdict(list)
for (d, c), v in vals.items():
    per[c].append(sum(v))  # sum across dimensions (XCC/SE) for one dispatch
for c in sorted(per):
    v = sorted(per[c])[len(per[c]) // 2]  # median over dispatches
    print(f"{c:24s} {v:16.4g}")
EOF
