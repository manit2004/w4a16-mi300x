"""Mid-M: tuned GM (w4a16_gemm.hip) vs the previous best (tuned MFMA / AITER / dense) per layer.
HIP-graph timing over cache-busting weight copies (fp16 activations)."""
import json, sys, torch
import w4a16 as k
sys.path.insert(0, "../vllm")
SHAPES = {"l70 qkv": (10240, 8192), "l70 o": (8192, 8192), "l70 gate_up": (57344, 8192), "l70 down": (8192, 28672),
          "q7 qkv": (4608, 3584), "q7 o": (3584, 3584), "q7 gate_up": (37888, 3584), "q7 down": (3584, 18944),
          "l8 qkv": (6144, 4096), "l8 o": (4096, 4096), "l8 gate_up": (28672, 4096), "l8 down": (4096, 14336)}
Ms = [int(a) for a in sys.argv[1].split(",")] if len(sys.argv) > 1 else [8, 16, 32, 64, 128, 256]
only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
old = {(r["layer"], r["M"]): r for r in json.load(open("../vllm/kernel_vs_aiter.json"))}
names = {"l70": "llama70b", "q7": "qwen7b", "l8": "llama8b"}


def tgraph(fn, ps, reps=20):
    for q in ps[:2]: fn(q)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(reps): fn(ps[i % len(ps)])
    g.replay(); torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t = 1e9
    for _ in range(3):
        st.record(); g.replay(); en.record(); torch.cuda.synchronize()
        t = min(t, st.elapsed_time(en) / reps * 1e3)
    return t

out = []
for name, (N, K) in SHAPES.items():
    if only and name not in only: continue
    w = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device="cuda")
    s = torch.rand(N, K // 128, device="cuda") * 0.01
    z = torch.randint(0, 16, (N, K // 128), dtype=torch.uint8, device="cuda")
    p = k.prepare(w, s, z)
    nc = max(2, -(-int(1.0e9) // w.numel()))
    ps = [p] + [k._clone(p) for _ in range(nc - 1)]
    for M in Ms:
        x = torch.randn(M, K, device="cuda", dtype=torch.float16)
        y = torch.empty(M, N, device="cuda", dtype=torch.float16)
        best = (1e9, None)
        for cfg in k.gemm_configs(M, N, K, 128):
            t = tgraph(lambda q: k.gemm(x, q, y=y, config=cfg), ps)
            if t < best[0]: best = (t, cfg)
        o = old.get((names[name.split()[0]] + " " + name.split()[1], M))
        prev = min(o["ours_us"], o["aiter_us"], o["fp16_us"]) if o else float("nan")
        bw = N * K / 2 / best[0] / 1e6
        print(f"{name:12s} M={M:4d}  GM {best[0]:7.1f} us ({bw:4.2f} TB/s)  prev best {prev:7.1f}  x{prev / best[0]:4.2f}  {best[1]}", flush=True)
        out.append(dict(layer=name, M=M, gm_us=best[0], prev_us=prev, cfg=best[1]))
    del ps; torch.cuda.empty_cache()
json.dump(out, open("bench_gemm.json", "w"), indent=1)
