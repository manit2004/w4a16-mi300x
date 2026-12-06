"""Correctness of gemv (M<=4) and mfma (M<=64) for bf16 and fp16 activations, sym and asym."""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import make_case  # noqa: E402
from w4a16 import prepare, matmul, configs, mfma_configs, tune  # noqa: E402
G = 128
worst = {}
for N, K in [(4608, 3584), (3584, 18944), (1000, 4096)]:  # Qwen2.5-7B qkv, down, ragged
    c = make_case(N, K)
    zeros = torch.randint(0, 16, c["s"].shape, dtype=torch.uint8, device="cuda")
    for zp in (None, zeros):
        p = prepare(c["qa"], c["s"], zp)
        z = 8 if zp is None else zp.float().repeat_interleave(G, 1)
        W = (c["q"].float() - z) * c["s"].float().repeat_interleave(G, 1)
        for dt in (torch.bfloat16, torch.float16):
            for M in (1, 2, 3, 4, 5, 8, 16, 33, 64):
                x = torch.randn(M, K, device="cuda", dtype=dt)
                ref = x.float() @ W.t()
                for cfg in (configs(K, G) if M <= 4 else mfma_configs(N, K, G)):
                    y = matmul(x, p, config=cfg)
                    assert y.dtype == dt
                    e = ((y.float() - ref).norm() / ref.norm()).item()
                    worst[str(dt)] = max(worst.get(str(dt), 0), e)
print("worst relative error:", {k: f"{v:.1e}" for k, v in worst.items()})
assert max(worst.values()) < 5e-3
p = prepare(make_case(4608, 3584)["qa"], torch.rand(4608, 28, device="cuda", dtype=torch.float16) * 0.01)
print("tune M=1 fp16:", tune(p, 1, dtype=torch.float16), "\\ntune M=8 fp16:", tune(p, 8, dtype=torch.float16))
