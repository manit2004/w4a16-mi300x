"""Shared helpers: load AITER's Triton W4A16 kernel without building aiter's C++ modules,
build synthetic int4 weights, and time calls with HIP graphs over cache-busting copies."""
import math, os, sys, types

import torch

DEV = "cuda"
DT = torch.bfloat16
AITER_SRC = os.environ.get("AITER_SRC")  # aiter source checkout; unset = use the installed aiter package

SHAPES = {  # name: (N, K)
    "L8B qkv": (6144, 4096), "L8B o": (4096, 4096),
    "L8B gate_up": (28672, 4096), "L8B down": (4096, 14336),
    "L70B qkv": (10240, 8192), "L70B o": (8192, 8192),
    "L70B gate_up": (57344, 8192), "L70B down": (8192, 28672),
}


def load_aiter():
    """Returns (gemm_a16w4, get_config_fn). With AITER_SRC set, loads the Triton kernel straight from the
    source tree (no need to build aiter's C++ modules)."""
    if not AITER_SRC:
        import aiter.ops.triton.gemm.basic.gemm_a16w4 as mod
        return mod.gemm_a16w4, mod._get_config

    def stub(name, path):
        m = types.ModuleType(name); m.__path__ = [path]; sys.modules[name] = m
    A = AITER_SRC + "/aiter"
    stub("aiter", A); stub("aiter.ops", A + "/ops"); stub("aiter.ops.triton", A + "/ops/triton")
    import aiter.ops.triton.gemm.basic.gemm_a16w4 as mod
    return mod.gemm_a16w4, mod._get_config


def make_case(N, K, G=128, layouts=("aiter",)):
    q = torch.randint(0, 16, (N, K), dtype=torch.int32, device=DEV)
    s = (torch.rand(N, K // G, device=DEV) * 0.02 + 0.001).to(DT)
    c = dict(q=q, s=s)
    if "aiter" in layouts:  # [N, K//2] uint8, low nibble = even k ; scales [N, K//G]
        c["qa"] = (q[:, 0::2] | (q[:, 1::2] << 4)).to(torch.uint8).contiguous()
    return c


def w_ref(c, G=128):
    return ((c["q"] - 8).float() * c["s"].float().repeat_interleave(G, 1)).to(DT)


def n_copies_for(nbytes, target=1.0e9):
    """Enough copies that the working set (>1 GB) overflows the 256 MB Infinity Cache."""
    return max(2, math.ceil(target / nbytes))


def time_graph(make_call, n_copies, reps=50, trials=5):
    """make_call(i) -> zero-arg callable on copy i. Returns best microseconds per call."""
    calls = [make_call(i % n_copies) for i in range(reps)]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for c in calls[: min(reps, n_copies + 2)]:
            c()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for c in calls:
            c()
    g.replay(); torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = math.inf
    for _ in range(trials):
        st.record(); g.replay(); en.record(); torch.cuda.synchronize()
        best = min(best, st.elapsed_time(en) * 1e3 / reps)
    return best


def measure_bw():
    """Copy bandwidth (read+write) in TB/s over a 2 GiB buffer."""
    n = 2 << 30
    a = torch.empty(n, dtype=torch.uint8, device=DEV); b = torch.empty_like(a)
    us = time_graph(lambda i: (lambda: b.copy_(a)), 1, reps=10)
    return 2 * n / (us * 1e-6) / 1e12
