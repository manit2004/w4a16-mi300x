"""Fused gate_up GEMV + SiLU-and-mul against GEMV then silu(g) * u, all configs, M = 1..4, bf16/fp16."""
import torch
from common import make_case
from w4a16 import prepare, matmul, gemv_silu, silu_configs

G = 128
worst = 0.0
for I, K in [(2304, 3584), (1000, 4096), (14336, 4096)]:
    c = make_case(2 * I, K)
    zp = torch.randint(0, 16, c["s"].shape, dtype=torch.uint8, device="cuda")
    p = prepare(c["qa"], c["s"], zp)
    for dt in (torch.bfloat16, torch.float16):
        for M in (1, 2, 3, 4):
            x = torch.randn(M, K, device="cuda", dtype=dt)
            gu = matmul(x, p).float()
            ref = torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]
            for cfg in silu_configs(K, G):
                y = gemv_silu(x, p, cfg).float()
                e = ((y - ref).norm() / ref.norm()).item()
                worst = max(worst, e)
                assert e < 1e-2, (I, K, M, dt, cfg, e)
print(f"silu fused: worst relative error vs unfused {worst:.1e}")
