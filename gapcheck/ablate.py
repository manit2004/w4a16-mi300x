"""Ablation of AITER's W4A16 kernel structure at small M.

Re-implements AITER's main loop (SCALE_PER_TILE path, symmetric, no act-order, EVEN_K)
with a MODE switch, using AITER's own tuned config and grid, so we can see where time goes:

  MODE 0  full      : load + unpack + dequant + tl.dot (MFMA)   -- should match AITER
  MODE 1  load      : load weight words only (cheap int add keeps loads alive)
  MODE 2  unpack    : load + unpack + convert to bf16, no dot (elementwise accumulate)
  MODE 3  gemv      : load + unpack + dequant + FMA dot-product per row (no MFMA, no LDS); M must be 1

All modes run the same split-K reduce as AITER (or a cheap one for modes 1/2).
"""
import argparse, math, os, sys

import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hip"))
from common import SHAPES, load_aiter, make_case, w_ref, n_copies_for, time_graph, measure_bw


@triton.jit
def _unpack_uint4(w, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    x0 = w & 0xF; x1 = (w >> 4) & 0xF; x2 = (w >> 8) & 0xF; x3 = (w >> 12) & 0xF
    x4 = (w >> 16) & 0xF; x5 = (w >> 20) & 0xF; x6 = (w >> 24) & 0xF; x7 = (w >> 28) & 0xF
    x = tl.join(tl.join(tl.join(x0, x4), tl.join(x2, x6)), tl.join(tl.join(x1, x5), tl.join(x3, x7)))
    return tl.reshape(x, (BLOCK_N, BLOCK_K))


@triton.jit
def ablate_kernel(a_ptr, b_ptr, c_ptr, s_ptr, M, N, K,
                  stride_am, stride_bn, stride_ck, stride_cm, stride_sn,
                  GROUP_K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                  BLOCK_K: tl.constexpr, NUM_KSPLIT: tl.constexpr, SPLITK_BLOCK: tl.constexpr,
                  MODE: tl.constexpr, CACHE: tl.constexpr):
    pid = tl.program_id(0)
    pid_k = pid % NUM_KSPLIT
    pid_n = pid // NUM_KSPLIT  # M fits in one tile for the shapes we probe
    num_k_iter: tl.constexpr = SPLITK_BLOCK // BLOCK_K
    k_begin = pid_k * num_k_iter
    offs_kw = tl.arange(0, BLOCK_K // 8)
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M) % M
    b_ptrs = b_ptr + offs_n[:, None] * stride_bn + (k_begin * (BLOCK_K // 8) + offs_kw)[None, :]
    s_rows = s_ptr + offs_n * stride_sn

    if MODE == 0:
        acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    elif MODE == 1:
        acc_i = tl.zeros((BLOCK_N, BLOCK_K // 8), dtype=tl.int32)
    elif MODE == 2:
        acc_f = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    else:
        acc_v = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k in range(k_begin, k_begin + num_k_iter):
        b = tl.load(b_ptrs, cache_modifier=CACHE)
        if MODE == 1:
            acc_i += b
        else:
            q = _unpack_uint4(b, BLOCK_N, BLOCK_K)
            g = (k * BLOCK_K) // GROUP_K
            scale = tl.load(s_rows + g).to(tl.float32)
            if MODE == 2:
                acc_f += (q - 8).to(tl.float32).to(tl.bfloat16).to(tl.float32)
            elif MODE == 0:
                a = tl.load(a_ptr + offs_m[None, :] * stride_am + (k * BLOCK_K + offs_k)[:, None])
                w = (q - 8).to(tl.float32).to(tl.bfloat16)
                acc += tl.dot(w, a) * scale[:, None]
            else:  # MODE 3: GEMV, M == 1
                a = tl.load(a_ptr + k * BLOCK_K + offs_k).to(tl.float32)
                w = (q - 8).to(tl.float32)
                acc_v += tl.sum(w * a[None, :], axis=1) * scale
        b_ptrs += BLOCK_K // 8

    c_row = c_ptr + pid_k * stride_ck
    if MODE == 0:
        offs_cm = tl.arange(0, BLOCK_M)
        tl.store(c_row + offs_cm[None, :] * stride_cm + offs_n[:, None], acc, mask=offs_cm[None, :] < M)
    elif MODE == 1:
        tl.store(c_row + offs_n, tl.sum(acc_i, axis=1).to(tl.float32))
    elif MODE == 2:
        tl.store(c_row + offs_n, tl.sum(acc_f, axis=1))
    else:
        tl.store(c_row + offs_n, acc_v)


@triton.jit
def reduce_kernel(p_ptr, y_ptr, MN, KS: tl.constexpr, KS_P2: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ks = tl.arange(0, KS_P2)
    v = tl.load(p_ptr + ks[:, None] * MN + offs[None, :], mask=(ks[:, None] < KS) & (offs[None, :] < MN), other=0.0)
    tl.store(y_ptr + offs, tl.sum(v, axis=0).to(y_ptr.dtype.element_ty), mask=offs < MN)


def run(mode, x, qa, s, cfg, G=128, ksplit=None, block_n=None, block_k=None, warps=None, stages=None, cache=None):
    M, K = x.shape; N = qa.shape[0]
    BM = cfg["BLOCK_SIZE_M"]; BN = block_n or cfg["BLOCK_SIZE_N"]; BK = block_k or cfg["BLOCK_SIZE_K"]
    KS = ksplit or cfg["NUM_KSPLIT"]
    split = triton.cdiv(K, KS); split = triton.cdiv(split, BK) * BK; KS = triton.cdiv(K, split)
    yp = torch.empty((KS, M, N), dtype=torch.float32, device=x.device)
    y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    w32 = qa.view(torch.int32)
    ablate_kernel[(KS * triton.cdiv(N, BN),)](
        x, w32, yp, s, M, N, K, x.stride(0), w32.stride(0), yp.stride(0), yp.stride(1), s.stride(0),
        GROUP_K=G, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, NUM_KSPLIT=KS, SPLITK_BLOCK=split, MODE=mode,
        CACHE=cache if cache is not None else (cfg["cache_modifier"] or ""),
        num_warps=warps or cfg["num_warps"], num_stages=stages or cfg["num_stages"],
        waves_per_eu=cfg["waves_per_eu"], matrix_instr_nonkdim=cfg["matrix_instr_nonkdim"])
    if KS > 1:
        reduce_kernel[(triton.cdiv(M * N, 1024),)](yp, y, M * N, KS=KS, KS_P2=triton.next_power_of_2(KS), BLOCK=1024)
    else:
        y.copy_(yp[0])
    return y


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="all")
    ap.add_argument("--M", type=int, default=1)
    args = ap.parse_args()
    gemm, get_config = load_aiter()
    bw = measure_bw()
    print(f"copy BW {bw:.2f} TB/s; M={args.M}; times in us; % = share of 4-bit bandwidth roofline")
    print(f"{'shape':14s} | {'roof':>6s} {'aiter':>7s} {'full':>7s} {'load':>7s} {'unpack':>7s} {'gemv':>7s} | "
          f"{'aiter%':>6s} {'full%':>6s} {'load%':>6s} {'unpk%':>6s} {'gemv%':>6s} | err full/gemv")
    names = list(SHAPES) if args.shapes == "all" else args.shapes.split(",")
    for name in names:
        N, K = SHAPES[name]
        cfg, _ = get_config(args.M, N, K)
        one = make_case(N, K)
        nc = n_copies_for(one["qa"].numel())
        cs = [(one["qa"], one["s"])] + [(one["qa"].clone(), one["s"].clone()) for _ in range(nc - 1)]
        x = torch.randn(args.M, K, device="cuda", dtype=torch.bfloat16)
        ref = x.float() @ w_ref(one).float().t()
        roof = (N * K // 2 + N * (K // 128) * 2) / (bw * 1e12) * 1e6
        t = {"aiter": time_graph(lambda i: (lambda c=cs[i]: gemm(x, c[0], c[1])), nc)}
        err = {}
        for mode, label in [(0, "full"), (1, "load"), (2, "unpack")] + ([(3, "gemv")] if args.M == 1 else []):
            out = run(mode, x, one["qa"], one["s"], cfg)
            if mode in (0, 3):
                err[label] = ((out.float() - ref).norm() / ref.norm()).item()
            t[label] = time_graph(lambda i, m=mode: (lambda c=cs[i]: run(m, x, c[0], c[1], cfg)), nc)
        g = t.get("gemv", float("nan"))
        print(f"{name:14s} | {roof:6.1f} {t['aiter']:7.1f} {t['full']:7.1f} {t['load']:7.1f} {t['unpack']:7.1f} {g:7.1f} | "
              + " ".join(f"{100*roof/t[k]:5.0f}%" if k in t else "     -" for k in ["aiter", "full", "load", "unpack", "gemv"])
              + f" | {err.get('full', float('nan')):.0e}/{err.get('gemv', float('nan')):.0e}", flush=True)
        del cs, one
        torch.cuda.empty_cache()
