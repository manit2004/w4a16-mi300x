"""Per-layer time: our W4A16 kernels (tuned per M) vs AITER gemm_a16w4 vs fp16 dense GEMM, fp16 activations.

Runs in the vLLM venv (AITER 0.1.28, the gemm_a16w4 that vllm-project/vllm#63280 selects on gfx942).
HIP-graph timing over enough weight copies to defeat the 256 MB Infinity Cache.
    /workspace/vllm_env/run.sh kernel_vs_aiter.py [--out kernel_vs_aiter.json]
"""
import argparse, json, os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hip"))
import w4a16 as k  # noqa: E402
from aiter.ops.triton.gemm.basic.gemm_a16w4 import gemm_a16w4  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernel_vs_aiter.json"))
ap.add_argument("--M", default="1,2,4,8,16,32,64,128,256,1024")
args = ap.parse_args()
Ms = [int(m) for m in args.M.split(",")]
G = 128
SHAPES = {  # name: (N, K)
    "qwen7b qkv": (4608, 3584), "qwen7b o": (3584, 3584), "qwen7b gate_up": (37888, 3584), "qwen7b down": (3584, 18944),
    "llama8b qkv": (6144, 4096), "llama8b gate_up": (28672, 4096), "llama8b down": (4096, 14336),
    "llama70b qkv": (10240, 8192), "llama70b o": (8192, 8192), "llama70b gate_up": (57344, 8192),
    "llama70b down": (8192, 28672),
}


def time_graph(fns, reps=20, trials=3):
    """fns[i]() launches the op on weight copy i; returns microseconds per call."""
    for f in fns[:2]:
        f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(reps):
            fns[i % len(fns)]()
    g.replay(); torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = float("inf")
    for _ in range(trials):
        st.record(); g.replay(); en.record(); torch.cuda.synchronize()
        best = min(best, st.elapsed_time(en) / reps * 1e3)
    return best


rows = []
print(f"{'layer':18s} {'M':>5s} | {'ours':>8s} {'aiter':>8s} {'fp16':>8s} | {'vs aiter':>8s} | our path")
for name, (N, K) in SHAPES.items():
    torch.manual_seed(0)
    w = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device="cuda")
    s = (torch.rand(N, K // G, device="cuda") * 0.01).half()
    z = torch.randint(0, 16, (N, K // G), dtype=torch.uint8, device="cuda")
    p = k.prepare(w, s, z)
    nc = max(2, -(-int(1.0e9) // w.numel()))
    copies = [(w, s, z, p)] + [(w.clone(), s.clone(), z.clone(), None) for _ in range(nc - 1)]
    copies = [(a, b, c, d or k.Prepared(a, p.meta.clone(), p.N, p.K, p.G)) for a, b, c, d in copies]
    wd = [k.dequant(c[3], torch.float16) for c in copies[:max(2, -(-int(1.0e9) // (N * K * 2)))]]
    for M in Ms:
        x = torch.randn(M, K, device="cuda", dtype=torch.float16)
        # correctness: ours vs aiter (same tensors)
        ref = gemm_a16w4(x, w, s, z)
        cfg, _ = k.tune(p, M, dtype=torch.float16) if M <= 64 else (dict(k.DENSE), 0)
        y = k.matmul(x, p, config=cfg)
        err = ((y.float() - ref.float()).norm() / ref.float().norm()).item()
        t_ours = time_graph([lambda c=c: k.matmul(x, c[3], config=cfg) for c in copies])
        t_aiter = time_graph([lambda c=c: gemm_a16w4(x, c[0], c[1], c[2]) for c in copies])
        t_fp16 = time_graph([lambda d=d: x @ d.t() for d in wd])
        path = "dense" if cfg.get("dense") else ("mfma" if "TN" in cfg else "gemv")
        print(f"{name:18s} {M:5d} | {t_ours:8.1f} {t_aiter:8.1f} {t_fp16:8.1f} | {t_aiter / t_ours:7.2f}x | {path} err={err:.1e}",
              flush=True)
        rows.append(dict(layer=name, N=N, K=K, M=M, ours_us=t_ours, aiter_us=t_aiter, fp16_us=t_fp16,
                         ours_path=path, ours_cfg=cfg, rel_err_vs_aiter=err))
    del copies, wd
    torch.cuda.empty_cache()
json.dump(rows, open(args.out, "w"), indent=1)
