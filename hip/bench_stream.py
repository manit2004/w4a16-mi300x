"""Streaming GEMV (v7) vs the current GEMV (v6), best config of each, per layer shape and M.
HIP-graph timing over cache-busting weight copies (as tune()). Bandwidth = (weights + meta) / time.

    run.sh bench_stream.py [--models l70,qwen7,l8] [--M 1,2,4] [--out bench_stream.json]
"""
import argparse, json
import torch
from common import make_case
import w4a16

SHAPES = {  # (N, K) of the four linear layers
    "l70": {"qkv": (10240, 8192), "o": (8192, 8192), "gate_up": (57344, 8192), "down": (8192, 28672)},
    "qwen7": {"qkv": (4608, 3584), "o": (3584, 3584), "gate_up": (37888, 3584), "down": (3584, 18944)},
    "l8": {"qkv": (6144, 4096), "o": (4096, 4096), "gate_up": (28672, 4096), "down": (4096, 14336)},
}


def time_cfg(x, ps, y, cfg, reps=20):
    for q in ps[:2]:
        w4a16.matmul(x, q, y=y, config=cfg)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(reps):
            w4a16.matmul(x, ps[i % len(ps)], y=y, config=cfg)
    g.replay(); torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t = float("inf")
    for _ in range(3):
        st.record(); g.replay(); en.record(); torch.cuda.synchronize()
        t = min(t, st.elapsed_time(en) / reps * 1e3)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="l70,qwen7,l8")
    ap.add_argument("--M", default="1,2,4")
    ap.add_argument("--out", default="bench_stream.json")
    a = ap.parse_args()
    res = []
    for model in a.models.split(","):
        for layer, (N, K) in SHAPES[model].items():
            c = make_case(N, K)
            p = w4a16.prepare(c["qa"], c["s"], torch.randint(0, 16, c["s"].shape, dtype=torch.uint8, device="cuda"))
            n_copies = max(2, -(-int(1.0e9) // p.w.numel()))
            ps = [p] + [w4a16._clone(p) for _ in range(n_copies - 1)]
            mb = (p.w.numel() + p.meta.numel() * 4) / 1e6
            for M in map(int, a.M.split(",")):
                x = torch.randn(M, K, device="cuda", dtype=torch.float16)
                y = torch.empty(M, N, device="cuda", dtype=torch.float16)
                old = min((time_cfg(x, ps, y, cfg), cfg) for cfg in w4a16.configs(K, p.G))
                new = min(((time_cfg(x, ps, y, cfg), cfg) for cfg in w4a16.stream_configs(M) + w4a16.lds_configs(M, K) + w4a16.mf1_configs(M, K, p.G)),
                          key=lambda t: t[0])
                r = dict(model=model, layer=layer, N=N, K=K, M=M, MB=round(mb, 1), old_us=round(old[0], 2),
                         new_us=round(new[0], 2), old_cfg=old[1], new_cfg=new[1],
                         old_TBs=round(mb / old[0], 2), new_TBs=round(mb / new[0], 2))
                res.append(r)
                print(f"{model:6s} {layer:8s} M={M} {mb:6.1f} MB  v6 {old[0]:7.2f} us ({r['old_TBs']:.2f} TB/s)  "
                      f"stream {new[0]:7.2f} us ({r['new_TBs']:.2f} TB/s)  x{old[0] / new[0]:.2f}  {new[1]}", flush=True)
            del ps
            torch.cuda.empty_cache()
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
