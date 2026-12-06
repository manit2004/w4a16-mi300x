"""Correctness + speed of the HIP W4A16 GEMV vs AITER gemm_a16w4 and the bandwidth roofline.

python bench_hip.py [--M 1,2,4] [--out bench_hip.json]
"""
import argparse, json, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import SHAPES, load_aiter, make_case, n_copies_for, time_graph, measure_bw  # noqa: E402
from w4a16 import gemv, prepare, configs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--M", default="1,2,4")
ap.add_argument("--out", default="bench_hip.json")
args = ap.parse_args()
Ms = [int(m) for m in args.M.split(",")]
G = 128
aiter_gemm, _ = load_aiter()


def ref(x, c, zeros=None):
    z = 8 if zeros is None else zeros.float().repeat_interleave(G, 1)
    W = (c["q"].float() - z) * c["s"].float().repeat_interleave(G, 1)
    return x.float() @ W.t()


def relerr(a, b):
    return ((a.float() - b).norm() / b.norm()).item()


# ---- correctness: every shape, M 1..4, every config, symmetric and with zero points, a ragged N
print("correctness (relative error vs fp32 reference; bf16 output rounding is ~2e-3):")
worst = 0.0
for name, (N, K) in list(SHAPES.items()) + [("ragged N", (1000, 4096))]:
    c = make_case(N, K)
    zeros = torch.randint(0, 16, c["s"].shape, dtype=torch.uint8, device="cuda")
    p_sym, p_zp = prepare(c["qa"], c["s"]), prepare(c["qa"], c["s"], zeros)
    for M in (1, 2, 3, 4):
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        r_sym, r_zp = ref(x, c), ref(x, c, zeros)
        for cfg in configs(K, G):
            worst = max(worst, relerr(gemv(x, p_sym, config=cfg), r_sym), relerr(gemv(x, p_zp, config=cfg), r_zp))
print(f"  worst relative error over all shapes, M, configs, sym/asym: {worst:.1e}")
assert worst < 5e-3, "correctness check failed"

# ---- speed
bw = measure_bw()
print(f"\ncopy BW {bw:.2f} TB/s. Times in us; % = share of the 4-bit bandwidth roofline.")
print(f"{'shape':14s} {'M':>2s} | {'roof':>6s} {'aiter':>7s} {'hip':>7s} | {'aiter%':>6s} {'hip%':>6s} | "
      f"{'speedup':>7s} | best config")
rows = []
for name, (N, K) in SHAPES.items():
    c = make_case(N, K)
    nc = n_copies_for(c["qa"].numel())
    cs = [(c["qa"], c["s"])] + [(c["qa"].clone(), c["s"].clone()) for _ in range(nc - 1)]
    ps = [prepare(w, s) for w, s in cs]
    for M in Ms:
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        roof = (N * K // 2 + N * (K // G) * 2) / (bw * 1e12) * 1e6
        t_aiter = time_graph(lambda i: (lambda c_=cs[i]: aiter_gemm(x, c_[0], c_[1])), nc)
        best = None
        for cfg in configs(K, G):
            t = time_graph(lambda i, cf=cfg: (lambda p_=ps[i]: gemv(x, p_, config=cf)), nc, reps=30, trials=3)
            if best is None or t < best[0]:
                best = (t, cfg)
        t_hip = time_graph(lambda i: (lambda p_=ps[i]: gemv(x, p_, config=best[1])), nc)
        cf = best[1]
        print(f"{name:14s} {M:2d} | {roof:6.1f} {t_aiter:7.1f} {t_hip:7.1f} | {100*roof/t_aiter:5.0f}% "
              f"{100*roof/t_hip:5.0f}% | {t_aiter/t_hip:6.2f}x | R={cf['R']} KT={cf['KT']} NV={cf['NV']} nt={int(cf['nt'])} pf={int(cf.get('pf', 0))}",
              flush=True)
        rows.append(dict(shape=name, N=N, K=K, M=M, roof_us=roof, aiter_us=t_aiter, hip_us=t_hip, config=cf))
    del cs, ps, c
    torch.cuda.empty_cache()
json.dump(dict(bw_tbs=bw, rows=rows), open(os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out), "w"), indent=1)
