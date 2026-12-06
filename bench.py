"""Is there still a W4A16 (int4 weight, bf16 activation) GEMM gap on MI300X?

Compares, per (M, N, K) shape:
  - vllm_triton : vLLM's TritonW4A16 kernel (what vLLM picks for dense W4A16 on gfx942)
  - aiter       : AITER's Triton gemm_a16w4 (gfx942-tuned, split-K; not wired into vLLM dense path)
  - bf16        : torch.matmul in BF16 (hipBLASLt), the unquantized baseline
against the memory roofline measured on this GPU.

Timing: HIP graph of many calls, cycling through enough weight copies that the
working set exceeds the 256 MB Infinity Cache, so weights really come from HBM.

Usage: python bench.py --aiter-src <path to aiter checkout> --vllm-src <path to vllm checkout>
"""
import argparse, math, re, sys, types, json

import torch

p = argparse.ArgumentParser()
p.add_argument("--aiter-src", required=True)
p.add_argument("--vllm-src", required=True)
p.add_argument("--group", type=int, default=128)
p.add_argument("--out", default="results.json")
args = p.parse_args()

dev = "cuda"
DT = torch.bfloat16

# ---------------------------------------------------------------- load kernels
def stub_pkg(name, path):
    m = types.ModuleType(name)
    m.__path__ = [path]
    sys.modules[name] = m

A = args.aiter_src + "/aiter"
stub_pkg("aiter", A)  # bypass aiter/__init__ (it JIT-builds C++ modules)
stub_pkg("aiter.ops", A + "/ops")
stub_pkg("aiter.ops.triton", A + "/ops/triton")
from aiter.ops.triton.gemm.basic.gemm_a16w4 import gemm_a16w4  # noqa: E402

# vLLM kernel: exec the file's kernel + launcher with vllm imports replaced by shims.
src = open(args.vllm_src + "/vllm/model_executor/kernels/linear/mixed_precision/triton_w4a16.py").read()
src = src.split("def _triton_w4a16_gemm_fake")[0]
src = re.sub(r"^from (vllm|\.)[^\n]*\([^)]*\)\n", "", src, flags=re.M)  # multi-line imports
src = re.sub(r"^\s*from (vllm|\.)[^\n]*\n", "", src, flags=re.M)        # single-line imports
rocm_mod = types.ModuleType("vllm.platforms.rocm"); rocm_mod.on_gfx1x = lambda: False
for n in ["vllm", "vllm.platforms"]:
    sys.modules[n] = types.ModuleType(n)
sys.modules["vllm.platforms.rocm"] = rocm_mod
header = (
    "import torch, types\n"
    "import triton, triton.language as tl\n"
    "current_platform = types.SimpleNamespace(is_rocm=lambda: True)\n"
    "scalar_types = types.SimpleNamespace(uint4b8=0, uint4=1, uint8b128=2)\n"
    "on_gfx1x = lambda: False  # gfx942 = MI300 path\n"
)
import os  # noqa: E402
os.makedirs("_extracted", exist_ok=True)
open("_extracted/vllm_triton_w4a16.py", "w").write(
    "# AUTO-EXTRACTED from vLLM (Apache-2.0) by bench.py; do not edit\n" + header + src)
sys.path.insert(0, "_extracted")
from vllm_triton_w4a16 import _triton_w4a16_gemm_impl as vllm_gemm  # noqa: E402

# ---------------------------------------------------------------- helpers
def time_graph(make_call, n_copies, reps=50):
    """make_call(i) -> zero-arg callable using weight copy i. Returns best us/call."""
    calls = [make_call(i % n_copies) for i in range(reps)]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for c in calls[: min(reps, n_copies + 2)]:
            c()  # warmup / JIT compile
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for c in calls:
            c()
    g.replay(); torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = math.inf
    for _ in range(5):
        st.record(); g.replay(); en.record(); torch.cuda.synchronize()
        best = min(best, st.elapsed_time(en) * 1e3 / reps)
    return best


def measure_bw():
    n = 2 << 30  # 2 GiB
    a = torch.empty(n, dtype=torch.uint8, device=dev)
    b = torch.empty_like(a)
    us = time_graph(lambda i: (lambda: b.copy_(a)), 1, reps=10)
    return 2 * n / (us * 1e-6) / 1e12  # TB/s (read + write)


def make_case(N, K, G):
    q = torch.randint(0, 16, (N, K), dtype=torch.int32, device=dev)
    s = (torch.rand(N, K // G, device=dev) * 0.02 + 0.001).to(DT)
    w_ref = ((q - 8).to(torch.float32) * s.float().repeat_interleave(G, 1)).to(DT)  # [N, K]
    # AITER layout: [N, K//2] uint8, low nibble = even k ; scales [N, K//G]
    qa = (q[:, 0::2] | (q[:, 1::2] << 4)).to(torch.uint8).contiguous()
    # vLLM layout: [K, N//8] int32, nibble j = column 8c+j ; scales [K//G, N]
    qt = q.t().contiguous().view(K, N // 8, 8)
    qv = torch.zeros(K, N // 8, dtype=torch.int32, device=dev)
    for j in range(8):
        qv |= qt[:, :, j] << (4 * j)
    return dict(qa=qa, sa=s.contiguous(), qv=qv, sv=s.t().contiguous(), w_ref=w_ref)


SHAPES = {  # name: (N, K)
    "L8B qkv": (6144, 4096), "L8B o": (4096, 4096),
    "L8B gate_up": (28672, 4096), "L8B down": (4096, 14336),
    "L70B qkv": (10240, 8192), "L70B o": (8192, 8192),
    "L70B gate_up": (57344, 8192), "L70B down": (8192, 28672),
}
MS = [1, 4, 16, 32, 64, 128, 256]

bw = measure_bw()
print(f"device: {torch.cuda.get_device_name(0)}  CUs={torch.cuda.get_device_properties(0).multi_processor_count}"
      f"  measured copy BW = {bw:.2f} TB/s (spec 5.3)")
G = args.group
rows = []
hdr = (f"{'shape':14s} {'M':>4s} | {'roof':>7s} {'vllm':>7s} {'aiter':>7s} {'bf16':>7s} | "
       f"{'vllm%':>6s} {'aiter%':>6s} | {'bf16/vllm':>9s} {'bf16/aiter':>10s} | relerr v/a")
print("times in microseconds; % = share of bandwidth roofline")
print(hdr); print("-" * len(hdr))
for name, (N, K) in SHAPES.items():
    one = make_case(N, K, G)
    w4_bytes = N * K // 2 + N * (K // G) * 2
    n_copies = max(2, math.ceil(1.0e9 / w4_bytes))
    cases = [one] + [{k: v.clone() for k, v in one.items() if k != "w_ref"} for _ in range(n_copies - 1)]
    nb = max(2, math.ceil(1.0e9 / (N * K * 2)))
    wbf = [one["w_ref"]] + [one["w_ref"].clone() for _ in range(nb - 1)]  # [N, K]; y = x @ W.T
    for M in MS:
        x = torch.randn(M, K, device=dev, dtype=DT)
        ref = x.float() @ one["w_ref"].float().t()
        roof_us = (w4_bytes + M * K * 2 + M * N * 2) / (bw * 1e12) * 1e6
        r = dict(shape=name, N=N, K=K, M=M, roof_us=roof_us)
        out = vllm_gemm(x, one["qv"], one["sv"], None, G)
        r["err_vllm"] = ((out.float() - ref).norm() / ref.norm()).item()
        r["vllm_us"] = time_graph(lambda i: (lambda c=cases[i]: vllm_gemm(x, c["qv"], c["sv"], None, G)), n_copies)
        out = gemm_a16w4(x, one["qa"], one["sa"])
        r["err_aiter"] = ((out.float() - ref).norm() / ref.norm()).item()
        r["aiter_us"] = time_graph(lambda i: (lambda c=cases[i]: gemm_a16w4(x, c["qa"], c["sa"])), n_copies)
        r["bf16_us"] = time_graph(lambda i: (lambda w=wbf[i]: torch.matmul(x, w.t())), nb)
        rows.append(r)
        print(f"{name:14s} {M:4d} | {roof_us:7.1f} {r['vllm_us']:7.1f} {r['aiter_us']:7.1f} {r['bf16_us']:7.1f} | "
              f"{100*roof_us/r['vllm_us']:5.0f}% {100*roof_us/r['aiter_us']:5.0f}% | "
              f"{r['bf16_us']/r['vllm_us']:8.2f}x {r['bf16_us']/r['aiter_us']:9.2f}x | "
              f"{r['err_vllm']:.0e}/{r['err_aiter']:.0e}", flush=True)
    del cases, wbf, one
    torch.cuda.empty_cache()

json.dump(dict(bw_tbs=bw, group=G, rows=rows), open(args.out, "w"), indent=1)
print("saved", args.out)
