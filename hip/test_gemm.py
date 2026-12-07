"""Correctness of w4a16_gemm (GM configs) against a dequantized fp32 reference."""
import sys, torch
import w4a16 as k
torch.manual_seed(0)
worst = 0
shapes = [(4608, 3584, 128), (8192, 8192, 128), (3584, 18944, 128), (1024, 2048, 256)]
Ms = [int(a) for a in sys.argv[1].split(",")] if len(sys.argv) > 1 else [5, 16, 17, 32, 48, 64, 100, 128, 256]
for N, K, G in shapes:
    w = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device="cuda")
    s = (torch.rand(N, K // G, device="cuda") * 0.02 + 0.001)
    z = torch.randint(0, 16, (N, K // G), dtype=torch.uint8, device="cuda")
    p = k.prepare(w, s, z)
    wd = k.dequant(p, torch.float32 if False else torch.float16).float()
    for dt in (torch.float16, torch.bfloat16):
        for M in Ms:
            x = torch.randn(M, K, device="cuda", dtype=dt)
            ref = x.float() @ wd.t()
            cfgs = k.gemm_configs(M, N, K, G)
            for cfg in cfgs:
                y = k.matmul(x, p, config=cfg).float()
                e = ((y - ref).norm() / ref.norm()).item()
                worst = max(worst, e)
                if e > 1e-2 or not torch.isfinite(y).all():
                    print("BAD", N, K, G, dt, M, cfg, e); sys.exit(1)
            print(f"N={N} K={K} G={G} {dt} M={M}: {len(cfgs)} configs ok", flush=True)
print("worst rel err", worst)
