"""Per-layer time on H100: vLLM's Machete and Marlin W4A16 kernels vs fp16 cuBLAS, fp16 activations.

The NVIDIA counterpart of kernel_vs_aiter.py: same layer shapes, M values, group size 128 with zero
points (AWQ-style uint4), and the same timing method (CUDA graph over enough weight copies to defeat
the cache). Machete is the kernel vLLM 0.34 picks for AWQ on Hopper; Marlin is its other candidate.
    /workspace/vllm_env/run.sh kernel_h100.py [--out kernel_h100.json]
"""
import argparse, json, os

import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    apply_gptq_marlin_linear, marlin_make_workspace_new, marlin_permute_scales, marlin_zero_points)
from vllm.model_executor.layers.quantization.utils.quant_utils import pack_rows
from vllm.scalar_type import scalar_types

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernel_h100.json"))
ap.add_argument("--M", default="1,2,4,8,16,32,64,128,256,1024")
args = ap.parse_args()
Ms = [int(m) for m in args.M.split(",")]
G = 128
U4 = scalar_types.uint4
SHAPES = {  # name: (N, K), as in kernel_vs_aiter.py
    "qwen7b qkv": (4608, 3584), "qwen7b o": (3584, 3584), "qwen7b gate_up": (37888, 3584), "qwen7b down": (3584, 18944),
    "llama8b qkv": (6144, 4096), "llama8b gate_up": (28672, 4096), "llama8b down": (4096, 14336),
    "llama70b qkv": (10240, 8192), "llama70b o": (8192, 8192), "llama70b gate_up": (57344, 8192),
    "llama70b down": (8192, 28672),
}
COPY_BYTES = int(1.0e9)  # weight bytes per timed set; H100 L2 is 50 MB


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


def read_bw():
    """Achievable HBM read rate (bytes/s): sum over a 4 GiB fp16 buffer."""
    x = torch.ones(2 << 30, dtype=torch.float16, device="cuda")
    out = torch.empty((), dtype=torch.float32, device="cuda")
    t = time_graph([lambda: torch.sum(x, dim=0, dtype=torch.float32, out=out)], reps=5)
    return x.numel() * 2 / (t * 1e-6)


def make_layer(N, K, seed):
    """Random uint4 weight with zero points: q [K, N], z [K/G, N] in 0..15, s [K/G, N] fp16."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randint(0, 16, (K, N), dtype=torch.int32, device="cuda", generator=gen)
    z = torch.randint(0, 16, (K // G, N), dtype=torch.int32, device="cuda", generator=gen)
    s = (torch.rand(K // G, N, device="cuda", generator=gen) * 0.01 + 0.001).half()
    return q, z, s


def machete_weights(q, z, s, K, N):
    packed = pack_rows(q, 4, K, N)  # [K/8, N] int32, 8 consecutive k per word
    wq = ops.machete_prepack_B(packed.t().contiguous().t(), a_type=torch.float16, b_type=U4,
                               group_scales_type=torch.float16)
    zs = (-1.0 * s * z.to(s.dtype)).contiguous()  # MacheteLinearKernel pre-applies scales to zero points
    return wq, s.contiguous(), zs


def marlin_weights(q, z, s, K, N):
    packed = pack_rows(q, 4, K, N)
    wq = ops.gptq_marlin_repack(packed, K, N, 4)
    return wq, marlin_permute_scales(s, K, N, G), marlin_zero_points(z, K // G, N, 4)


def main():
    bw = read_bw()
    print(f"H100 read bandwidth (fp16 sum over 4 GiB): {bw / 1e12:.2f} TB/s")
    ws = marlin_make_workspace_new(torch.device("cuda"), 4)
    rows = []
    print(f"{'layer':18s} {'M':>5s} | {'machete':>8s} {'marlin':>8s} {'fp16':>8s} | {'floor':>6s} {'mach %':>6s} | err mach/marlin")
    for name, (N, K) in SHAPES.items():
        wbytes = N * K // 2 + 2 * 2 * N * K // G  # int4 weights + fp16 scales + fp16 zeros
        nc = max(2, -(-COPY_BYTES // (N * K // 2)))
        layers = [make_layer(N, K, i) for i in range(nc)]
        mach = [machete_weights(q, z, s, K, N) for q, z, s in layers]
        marl = [marlin_weights(q, z, s, K, N) for q, z, s in layers]
        q0, z0, s0 = layers[0]
        w_ref = ((q0 - z0.repeat_interleave(G, 0)).float() * s0.float().repeat_interleave(G, 0))  # [K, N]
        del layers
        nd = max(2, -(-COPY_BYTES // (N * K * 2)))
        wd = [w_ref.half().contiguous() for _ in range(nd)]
        floor_us = wbytes / bw * 1e6
        for M in Ms:
            x = torch.randn(M, K, device="cuda", dtype=torch.float16)
            ref = x.float() @ w_ref
            f_mach = [lambda m=m: ops.machete_mm(a=x, b_q=m[0], b_type=U4, b_group_scales=m[1],
                                                  b_group_zeros=m[2], b_group_size=G) for m in mach]
            f_marl = [lambda m=m: apply_gptq_marlin_linear(x, m[0], m[1], m[2], ws, U4, N, K) for m in marl]
            err = [((f[0]().float() - ref).norm() / ref.norm()).item() for f in (f_mach, f_marl)]
            t_mach = time_graph(f_mach)
            t_marl = time_graph(f_marl)
            t_fp16 = time_graph([lambda d=d: x @ d for d in wd])
            print(f"{name:18s} {M:5d} | {t_mach:8.1f} {t_marl:8.1f} {t_fp16:8.1f} | {floor_us:6.1f} {floor_us / t_mach:6.0%} | "
                  f"{err[0]:.1e} {err[1]:.1e}", flush=True)
            rows.append(dict(layer=name, N=N, K=K, M=M, machete_us=t_mach, marlin_us=t_marl, fp16_us=t_fp16,
                             read_floor_us=floor_us, rel_err_machete=err[0], rel_err_marlin=err[1]))
        del mach, marl, wd, w_ref
        torch.cuda.empty_cache()
    json.dump(dict(read_bw_bytes_per_s=bw, gpu=torch.cuda.get_device_name(), rows=rows), open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
