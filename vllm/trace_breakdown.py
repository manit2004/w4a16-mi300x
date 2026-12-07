"""Per-decode-step breakdown of a rocprofv3 kernel trace (csv) of profile_decode.py.

    python trace_breakdown.py DIR/trace_kernel_trace.csv [--steps 200]

Steps are split at the embedding kernel (one per forward pass). Uses the last `--steps` steps that look like
decode (similar kernel count), i.e. the final generate() call. Reports, per step: wall span, GPU busy time,
idle gaps, and time per kernel category.
"""
import argparse, re
import pandas as pd

CATS = [  # (category, regex on kernel name), first match wins
    ("w4a16 gemv", r"w4a16_gemv"),
    ("w4a16 mfma", r"w4a16_mfma"),
    ("w4a16 dequant", r"dequant_kernel"),
    ("aiter gemm_a16w4", r"gemm_a16w4|_gemm_a16_w4"),
    ("lm_head / dense gemm", r"wvSplitK|Cijk|gemm|hipblaslt|Gemm"),
    ("attention", r"paged_attention|attn|flash"),
    ("kv cache write", r"reshape_and_cache"),
    ("rmsnorm(+add)", r"rmsnorm|rms_norm"),
    ("silu*mul", r"silu"),
    ("rope / qkv glue", r"fused_add_cat|rotary|rope|triton_poi_fused_[0-9]+$"),
    ("embedding", r"embedding"),
    ("sampling / bookkeeping", r"gumbel|sample|_post_update|_prepare_|_compute_slot|_gather_block|_combine_|argmax|topk"),
    ("memcpy", r"copyBuffer|copy"),
]


def cat(name):
    for c, rx in CATS:
        if re.search(rx, name):
            return c
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--top", type=int, default=0, help="also list the N most expensive kernels")
    ap.add_argument("--marker", default="embedding", help="regex of a kernel that runs once per forward pass "
                    "(e.g. wvSplitK, the lm_head GEMV, when the embedding is fused into another kernel)")
    a = ap.parse_args()
    d = pd.read_csv(a.csv, usecols=["Kernel_Name", "Start_Timestamp", "End_Timestamp"])
    d = d.sort_values("Start_Timestamp").reset_index(drop=True)
    d["dur"] = (d.End_Timestamp - d.Start_Timestamp) / 1e3  # us
    d["cat"] = d.Kernel_Name.map(cat)
    starts = d.index[d.Kernel_Name.str.contains(a.marker)].tolist()
    steps = []
    for i0, i1 in zip(starts[:-1], starts[1:]):
        steps.append((i0, i1))
    counts = pd.Series([i1 - i0 for i0, i1 in steps])
    mode = counts.iloc[-a.steps:].mode()[0]
    sel = [(i0, i1) for i0, i1 in steps[-(a.steps + 5):-1] if abs((i1 - i0) - mode) <= 0.1 * mode][-a.steps:]
    rows = []
    for i0, i1 in sel:
        s = d.iloc[i0:i1]
        span = (d.Start_Timestamp[i1] - d.Start_Timestamp[i0]) / 1e3
        busy = s.dur.sum()
        r = {"span": span, "busy": busy, "idle": span - busy, "n": i1 - i0}
        r.update(s.groupby("cat").dur.sum().to_dict())
        rows.append(r)
    t = pd.DataFrame(rows).fillna(0)
    m = t.median()
    print(f"{len(t)} decode steps, {int(m.n)} kernels/step")
    print(f"  wall span per step  {m.span:8.1f} us")
    print(f"  GPU busy (sum)      {m.busy:8.1f} us  ({m.busy / m.span:.0%})")
    print(f"  idle / gaps         {m.span - m.busy:8.1f} us  ({(m.span - m.busy) / m.span:.0%}), "
          f"{(m.span - m.busy) / m.n:.2f} us per kernel boundary")
    print("  by category (median us/step, share of span, kernels/step):")
    cnt = d.iloc[sel[-1][0]:sel[-1][1]].groupby("cat").size()
    for c in sorted([c for c in t.columns if c not in ("span", "busy", "idle", "n")], key=lambda c: -m[c]):
        print(f"    {c:24s} {m[c]:8.1f}  {m[c] / m.span:5.1%}  {cnt.get(c, 0):4d}")
    if a.top:
        last = pd.concat([d.iloc[i0:i1] for i0, i1 in sel])
        g = last.groupby(last.Kernel_Name.str.slice(0, 100)).dur.agg(["sum", "count", "mean"])
        g["sum"] /= len(sel)
        g["count"] /= len(sel)
        print(g.sort_values("sum", ascending=False).head(a.top).round(2).to_string())


if __name__ == "__main__":
    main()
