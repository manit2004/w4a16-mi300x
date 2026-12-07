"""Summarize profile_h100.sh traces: where each engine step's GPU time goes.

    python3 profile_summary.py profiles/h100sxm_qwen7b_c16.sqlite [...]   (nsys export --type sqlite first)

Steps are split at `_compute_slot_mappings_kernel` (launched once per engine step). A step longer than
MIXED_X times the median step is counted as a mixed step (it carries prompt tokens: prefill); the rest are
pure decode. Per class: mean step time, and its split into kernel categories plus idle GPU time.
"""
import json, re, sqlite3, statistics, sys

MIXED_X = 1.5
CATS = [  # (category, regex on the demangled kernel name), first match wins
    ("w4a16 GEMM", r"machete|Marlin|marlin"),
    ("attention", r"flash::|FlashAttn|reshape_and_cache|paged_attention|unified_attention"),
    ("lm_head / dense GEMM", r"nvjet|cublas|gemm|Gemm|sm90_xmma|cutlass"),
    ("norm / act / rope (fused)", r"^triton_|rms_norm|silu|rotary"),
    ("sampling", r"SoftMax|TopK|TopP|Sampling|_temperature|_post_update|argmax|Radix"),
]
STEP_MARK = "_compute_slot_mappings_kernel"


def cat(name):
    for c, rx in CATS:
        if re.search(rx, name):
            return c
    return "other"


def summarize(path):
    db = sqlite3.connect(path)
    ks = db.execute("""select k.start, k.end, s.value, d.value from CUPTI_ACTIVITY_KIND_KERNEL k
                       join StringIds s on k.shortName = s.id join StringIds d on k.demangledName = d.id
                       order by k.start""").fetchall()
    marks = [i for i, k in enumerate(ks) if k[2] == STEP_MARK]
    steps = []
    for a, b in zip(marks, marks[1:]):  # full steps only
        span = ks[b][0] - ks[a][0]
        by, busy_end, busy = {}, ks[a][0], 0
        for st, en, short, dem in ks[a:b]:
            c = cat(short if short != "device_kernel" else dem)
            by[c] = by.get(c, 0) + (en - st)
            busy += max(0, en - max(st, busy_end)); busy_end = max(busy_end, en)
        by["idle (no kernel running)"] = span - busy
        steps.append((span, by))
    med = statistics.median(s for s, _ in steps)
    out = {}
    for cls, sel in (("decode", lambda s: s <= MIXED_X * med), ("mixed", lambda s: s > MIXED_X * med)):
        ss = [(s, by) for s, by in steps if sel(s)]
        if not ss:
            continue
        tot = sum(s for s, _ in ss)
        cats = {}
        for _, by in ss:
            for c, t in by.items():
                cats[c] = cats.get(c, 0) + t
        out[cls] = dict(steps=len(ss), mean_step_ms=tot / len(ss) / 1e6, share_of_time=tot / sum(s for s, _ in steps),
                        ms_per_step={c: t / len(ss) / 1e6 for c, t in sorted(cats.items(), key=lambda x: -x[1])})
    return out


def main():
    res = {}
    for p in sys.argv[1:]:
        r = res[p] = summarize(p)
        print(f"\n{p}")
        for cls, d in r.items():
            print(f"  {cls}: {d['steps']} steps, mean {d['mean_step_ms']:.2f} ms, {d['share_of_time']:.0%} of GPU time")
            for c, t in d["ms_per_step"].items():
                print(f"    {c:28s} {t:7.3f} ms  {t / d['mean_step_ms']:5.1%}")
    out = re.sub(r"_c\d+\.sqlite$", "_summary.json", sys.argv[1])
    json.dump(res, open(out, "w"), indent=1)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
