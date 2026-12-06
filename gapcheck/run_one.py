"""Run AITER gemm_a16w4 on one shape (no graphs) so rocprofv3 can trace/count kernels.

python run_one.py --shape "L70B gate_up" --M 1 --iters 200
"""
import argparse

import torch

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hip"))
from common import SHAPES, load_aiter, make_case, n_copies_for
from w4a16 import gemv as hip_gemv

p = argparse.ArgumentParser()
p.add_argument("--shape", default="L70B gate_up")
p.add_argument("--M", type=int, default=1)
p.add_argument("--iters", type=int, default=200)
p.add_argument("--R", type=int, default=4)
p.add_argument("--KT", type=int, default=0)
p.add_argument("--nt", type=int, default=1)
p.add_argument("--op", default="gemm", choices=["gemm", "readsum", "hip"],
               help="readsum: plain torch sum over the weight buffer, to calibrate FETCH_SIZE")
a = p.parse_args()

gemm, get_config = load_aiter()
N, K = SHAPES[a.shape]
cfg, _ = get_config(a.M, N, K)
print("config:", a.shape, "M=", a.M, cfg)
one = make_case(N, K)
nc = n_copies_for(one["qa"].numel())
ws = [(one["qa"].clone(), one["s"].clone()) for _ in range(nc)]
x = torch.randn(a.M, K, device="cuda", dtype=torch.bfloat16)
for i in range(a.iters):
    w, s = ws[i % nc]
    if a.op == "gemm":
        gemm(x, w, s)
    elif a.op == "hip":
        hip_gemv(x, w, s, R=a.R, KT=a.KT or None, nt=bool(a.nt))
    else:
        w.view(torch.int32).sum(dtype=torch.int64)
torch.cuda.synchronize()
print("done")
