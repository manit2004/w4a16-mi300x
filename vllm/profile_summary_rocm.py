"""Summarize profile_mi300x.sh kernel traces like profile_summary.py does for H100 (same step split).

    python profile_summary_rocm.py OUT.json C1:TRACE_DIR1 C16:TRACE_DIR16 ...

One trace per concurrency level (profile_serve_offline.py under rocprofv3). Kernels are split at idle gaps
> GAP_S seconds; the last segment with engine steps is the measured part (after the warm-up). Within a
level, steps are split at `_compute_slot_mappings_kernel` (once per engine step); steps longer than MIXED_X x
the median are "mixed" (carry prompt tokens), the rest pure decode. Idle = step span not covered by a kernel.
"""
import glob, json, re, sys
import pandas as pd

MIXED_X, GAP_S = 1.5, 5.0
STEP_MARK = "_compute_slot_mappings_kernel"
CATS = [  # (category, regex on kernel name), first match wins; names match profile_summary.py where they can
    ("w4a16 GEMM", r"w4a16_|dequant_kernel|gemm_a16w4|_gemm_a16_w4"),
    ("w4a16 dense fp16 GEMM", r"Cijk|hipblaslt|Gemm_|_MT\d"),  # hipBLASLt after dequant (prefill); lm_head too
    ("lm_head (wvSplitK)", r"wvSplitK|wvSpltK"),
    ("attention", r"paged_attention|unified_attention|attn|flash|reshape_and_cache|fmha|mla"),
    ("norm / act / rope (fused)", r"^triton_|rms_norm|rmsnorm|silu|rotary|rope|fused_add"),
    ("sampling", r"SoftMax|softmax|TopK|topk|TopP|Sampling|_temperature|_post_update|argmax|gumbel|Radix|sort"),
]


def cat(name):
    for c, rx in CATS:
        if re.search(rx, name):
            return c
    return "other"


def main():
    out = sys.argv[1]
    res = {}
    for arg in sys.argv[2:]:
        C, tdir = arg.split(":", 1)
        files = glob.glob(f"{tdir}/**/*kernel_trace.csv", recursive=True)
        d = pd.concat([pd.read_csv(f, usecols=["Kernel_Name", "Start_Timestamp", "End_Timestamp"]) for f in files])
        d = d.sort_values("Start_Timestamp").reset_index(drop=True)
        st, en, nm = d.Start_Timestamp.values, d.End_Timestamp.values, d.Kernel_Name.values
        cut = [0] + [i for i in range(1, len(d)) if st[i] - en[i - 1] > GAP_S * 1e9] + [len(d)]
        segs = [(a, b) for a, b in zip(cut, cut[1:]) if sum(STEP_MARK in n for n in nm[a:b]) > 20]
        a, b = segs[-1]
        summarize_level(res, C, d, st, en, nm, a, b)
    json.dump(res, open(out, "w"), indent=1)
    print(f"\nwrote {out}")


def summarize_level(res, C, d, st, en, nm, a, b):
    if True:
        marks = [i for i in range(a, b) if STEP_MARK in nm[i]]
        steps = []
        for i0, i1 in zip(marks, marks[1:]):
            span = st[i1] - st[i0]
            by, busy, busy_end = {}, 0, st[i0]
            for j in range(i0, i1):
                c = cat(nm[j])
                by[c] = by.get(c, 0) + (en[j] - st[j])
                busy += max(0, en[j] - max(st[j], busy_end)); busy_end = max(busy_end, en[j])
            by["idle (no kernel running)"] = span - busy
            steps.append((span, by, i1 - i0))
        med = sorted(s for s, _, _ in steps)[len(steps) // 2]
        r = res[f"c{C}"] = {}
        print(f"\nconcurrency {C}: {len(steps)} steps")
        for cls, sel in (("decode", lambda s: s <= MIXED_X * med), ("mixed", lambda s: s > MIXED_X * med)):
            ss = [x for x in steps if sel(x[0])]
            if not ss:
                continue
            tot = sum(s for s, _, _ in ss)
            cats = {}
            for _, by, _ in ss:
                for c, t in by.items():
                    cats[c] = cats.get(c, 0) + t
            r[cls] = dict(steps=len(ss), mean_step_ms=tot / len(ss) / 1e6, share_of_time=tot / sum(s for s, _, _ in steps),
                          kernels_per_step=sum(n for _, _, n in ss) / len(ss),
                          ms_per_step={c: t / len(ss) / 1e6 for c, t in sorted(cats.items(), key=lambda x: -x[1])})
            q = r[cls]
            print(f"  {cls}: {q['steps']} steps, mean {q['mean_step_ms']:.2f} ms, {q['share_of_time']:.0%} of GPU time, "
                  f"{q['kernels_per_step']:.0f} kernels/step")
            for c, t in q["ms_per_step"].items():
                print(f"    {c:28s} {t:7.3f} ms  {t / q['mean_step_ms']:5.1%}")
        # top kernels of decode steps, for drilling down
        dec = [x for x in zip(marks, marks[1:]) if st[x[1]] - st[x[0]] <= MIXED_X * med]
        rows = pd.concat([d.iloc[i0:i1] for i0, i1 in dec[-50:]])
        g = (rows.End_Timestamp - rows.Start_Timestamp).groupby(rows.Kernel_Name.str.slice(0, 90)).sum() / 1e3 / min(50, len(dec))
        r["decode_top_kernels_us"] = g.sort_values(ascending=False).head(15).round(1).to_dict()


if __name__ == "__main__":
    main()
