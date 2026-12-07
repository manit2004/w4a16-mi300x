"""Correctness of the streaming GEMV (w4a16_stream.hip) for every config, M = 1..4, bf16/fp16, sym/asym."""
import torch
from common import make_case
from w4a16 import prepare, matmul, stream_configs, lds_configs, mf1_configs

G = 128
worst = {}
for N, K in [(4608, 3584), (3584, 18944), (1000, 4096), (520, 2080 * 2)]:  # qkv, down, ragged N, K % 2048 != 0
    if K % G:
        continue
    c = make_case(N, K)
    zeros = torch.randint(0, 16, c["s"].shape, dtype=torch.uint8, device="cuda")
    for zp in (None, zeros):
        p = prepare(c["qa"], c["s"], zp)
        z = 8 if zp is None else zp.float().repeat_interleave(G, 1)
        W = (c["q"].float() - z) * c["s"].float().repeat_interleave(G, 1)
        for dt in (torch.bfloat16, torch.float16):
            for M in (1, 2, 3, 4):
                x = torch.randn(M, K, device="cuda", dtype=dt)
                ref = x.float() @ W.t()
                for cfg in stream_configs(M) + lds_configs(M, K) + mf1_configs(M, K, G):
                    y = matmul(x, p, config=cfg)
                    e = ((y.float() - ref).norm() / ref.norm()).item()
                    key = f"{dt} M={M}"
                    worst[key] = max(worst.get(key, 0), e)
                    assert e < 5e-3, (N, K, M, dt, cfg, e)
print("stream: worst relative error", {k: f"{v:.1e}" for k, v in worst.items()})
