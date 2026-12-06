"""Correctness + speed of the HIP MFMA W4A16 kernel (4 < M <= 64) vs AITER gemm_a16w4 and BF16 hipBLASLt.

python bench_mfma.py [--M 8,16,32,64]
"""
import argparse, json, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import SHAPES, load_aiter, make_case, w_ref, n_copies_for, time_graph, measure_bw  # noqa: E402
from w4a16 import mfma, prepare, mfma_configs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--M", default="8,16,32,64")
ap.add_argument("--out", default="bench_mfma.json")
args = ap.parse_args()
Ms = [int(m) for m in args.M.split(",")]
G = 128
aiter_gemm, _ = load_aiter()


def ref(x, c, zeros=None):
    z = 8 if zeros is None else zeros.float().repeat_interleave(G, 1)
    W = (c["q"].float() - z) * c["s"].float().repeat_interleave(G, 1)
    return x.float() @ W.t()


print("correctness (relative error vs fp32 reference):")
worst = 0.0
for name, (N, K) in [("L8B qkv", SHAPES["L8B qkv"]), ("L70B down", SHAPES["L70B down"]), ("ragged N", (1000, 4096))]:
    c = make_case(N, K)
    zeros = torch.randint(0, 16, c["s"].shape, dtype=torch.uint8, device="cuda")
    ps, pz = prepare(c["qa"], c["s"]), prepare(c["qa"], c["s"], zeros)
    for M in (1, 5, 8, 15, 16, 17, 31, 33, 48, 64):
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        rs, rz = ref(x, c), ref(x, c, zeros)
        for cfg in mfma_configs(N, K, G):
            e = max(((mfma(x, ps, config=cfg).float() - rs).norm() / rs.norm()).item(),
                    ((mfma(x, pz, config=cfg).float() - rz).norm() / rz.norm()).item())
            worst = max(worst, e)
print(f"  worst: {worst:.1e}")
assert worst < 5e-3, "correctness check failed"

bw = measure_bw()
print(f"\ncopy BW {bw:.2f} TB/s. Times in us; % = share of 4-bit bandwidth roofline.")
print(f"{'shape':14s} {'M':>3s} | {'roof':>6s} {'bf16':>7s} {'aiter':>7s} {'hip':>7s} | {'hip%':>5s} | "
      f"{'vs aiter':>8s} {'vs bf16':>8s} | config")
rows = []
for name, (N, K) in SHAPES.items():
    c = make_case(N, K)
    nc = n_copies_for(c["qa"].numel())
    cs = [(c["qa"], c["s"])] + [(c["qa"].clone(), c["s"].clone()) for _ in range(nc - 1)]
    ps = [prepare(w, s) for w, s in cs]
    nb = max(2, -(-int(1e9) // (N * K * 2)))
    wb = [w_ref(c)] + [w_ref(c) for _ in range(nb - 1)]
    for M in Ms:
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        roof = (N * K // 2 + N * (K // G) * 2) / (bw * 1e12) * 1e6
        t_bf = time_graph(lambda i: (lambda w_=wb[i]: x @ w_.t()), nb)
        t_ai = time_graph(lambda i: (lambda c_=cs[i]: aiter_gemm(x, c_[0], c_[1])), nc)
        best = None
        for cfg in mfma_configs(N, K, G):
            t = time_graph(lambda i, cf=cfg: (lambda p_=ps[i]: mfma(x, p_, config=cf)), nc, reps=30, trials=3)
            if best is None or t < best[0]:
                best = (t, cfg)
        t_hip = time_graph(lambda i: (lambda p_=ps[i]: mfma(x, p_, config=best[1])), nc)
        cf = best[1]
        print(f"{name:14s} {M:3d} | {roof:6.1f} {t_bf:7.1f} {t_ai:7.1f} {t_hip:7.1f} | {100*roof/t_hip:4.0f}% | "
              f"{t_ai/t_hip:7.2f}x {t_bf/t_hip:7.2f}x | TN={cf['TN']} WPB={cf['WPB']} nt={int(cf['nt'])}", flush=True)
        rows.append(dict(shape=name, N=N, K=K, M=M, roof_us=roof, bf16_us=t_bf, aiter_us=t_ai, hip_us=t_hip, config=cf))
    del cs, ps, wb, c
    torch.cuda.empty_cache()
json.dump(dict(bw_tbs=bw, rows=rows), open(os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out), "w"), indent=1)
