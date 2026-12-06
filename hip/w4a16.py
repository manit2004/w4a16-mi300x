"""ctypes wrapper for the HIP W4A16 kernels on MI300X (gfx942). Build first: ./build.sh

    p = prepare(w, scales, zeros)        # once, at model load
    y = matmul(x, p, config=cfg)         # x [M, K] bf16/fp16 -> y [M, N], any M

Paths, chosen by the config (see tune()):
    GEMV   (config has "R")      M <= 4
    MFMA   (config has "TN")     M <= 64
    dense  ({"dense": True})     any M: dequantize to fp16/bf16, then hipBLASLt GEMM (prefill, big batches)
    AITER  ({"aiter": True})     any M: AITER's Triton gemm_a16w4 on the same packed weight, when AITER is
                                 installed and prepare(..., keep_scales=dtype) kept the scales / zeros it needs
"""
import ctypes, os
from dataclasses import dataclass

import torch

_LIB = ctypes.CDLL(os.environ.get("W4A16_LIB") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "libw4a16.so"))
_LIB.w4a16_gemv.restype = ctypes.c_int
_LIB.w4a16_gemv.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 10 + [ctypes.c_void_p]


@dataclass
class Prepared:
    w: torch.Tensor      # [N, K/2] uint8 (AITER gemm_a16w4 layout)
    meta: torch.Tensor   # [N, K/G] int32: bf16 scale bits << 16 | zero point
    N: int
    K: int
    G: int
    s: torch.Tensor = None  # [N, K/G] scales in the activation dtype, for the AITER path (optional)
    z: torch.Tensor = None  # [N, K/G] uint8 zero points for the AITER path (None: 8)


def prepare(w, scales, zeros=None, keep_scales=None):
    """w [N, K/2] uint8; scales [N, K/G] (bf16/fp16/fp32, stored as bf16); zeros [N, K/G] uint8 or None (= 8).
    keep_scales=dtype also keeps scales (in that dtype) and zeros, so the AITER path can be used."""
    N, K = w.shape[0], w.shape[1] * 2
    G = K // scales.shape[1]
    assert w.dtype == torch.uint8 and scales.shape[0] == N
    sb = scales.to(torch.bfloat16).contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    z = torch.full_like(sb, 8) if zeros is None else zeros.to(torch.int64)
    assert int(z.min()) >= 0 and int(z.max()) <= 15
    meta = ((sb << 16) | z).to(torch.int32).contiguous()  # wraps to int32 bit pattern
    p = Prepared(w.contiguous(), meta, N, K, G)
    if keep_scales is not None:
        p.s = scales.to(keep_scales).contiguous()
        p.z = None if zeros is None else zeros.to(torch.uint8).contiguous()
    return p


def _clone(p):
    c = lambda t: None if t is None else t.clone()  # noqa: E731
    return Prepared(p.w.clone(), p.meta.clone(), p.N, p.K, p.G, c(p.s), c(p.z))


def default_config(M, N, K, G):
    """Heuristic config (R rows per thread, KT threads along K, NV 16-byte vectors per row, nt)."""
    nv = 1
    kc = K // (32 * nv)
    best = None
    for kt in (256, 128, 64):  # least idle threads, ties to larger KT
        eff = kc / (-(-kc // kt) * kt)
        if best is None or eff > best[0] + 1e-9:
            best = (eff, kt)
    return dict(R=4 if M == 1 else 2, KT=best[1], NV=nv, nt=True, pf=False)


def gemv(x, p, R=None, KT=None, NV=None, nt=None, y=None, config=None, pf=None):
    M, K = x.shape
    assert x.dtype in (torch.bfloat16, torch.float16) and x.is_contiguous() and 1 <= M <= 4 and K == p.K
    cfg = dict(config or default_config(M, p.N, p.K, p.G))
    for k, v in dict(R=R, KT=KT, NV=NV, nt=nt, pf=pf).items():
        if v is not None:
            cfg[k] = v
    if y is None:
        y = torch.empty((M, p.N), dtype=x.dtype, device=x.device)
    err = _LIB.w4a16_gemv(x.data_ptr(), p.w.data_ptr(), p.meta.data_ptr(), y.data_ptr(),
                          M, p.N, p.K, p.G, cfg["R"], cfg["KT"], cfg["NV"], int(cfg["nt"]),
                          int(cfg.get("pf", False)), int(x.dtype == torch.float16),
                          torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"w4a16_gemv failed: hip error {err} (config {cfg})")
    return y


def configs(K, G):
    """All valid configs, for tuning."""
    out = []
    for R in (1, 2, 4, 8):
        for KT in (64, 128, 256):
            for NV in (1,):  # NV=2 never won in tuning and is not compiled
                if K % (32 * NV) or G % (32 * NV) or KT * 32 * NV > K:
                    continue
                for nt in (True, False):
                    for pf in (False, True):
                        if pf and K // (32 * NV * KT) < 2:  # prefetch needs >= 2 iterations per thread
                            continue
                        out.append(dict(R=R, KT=KT, NV=NV, nt=nt, pf=pf))
    return out


def tune(p, M, reps=20, dtype=torch.bfloat16):
    """Pick the fastest config for (p, M). Candidates: GEMV (M <= 4), MFMA (M <= 64), dense (M > 4) and
    AITER gemm_a16w4 (any M, if usable for p).
    HIP-graph timing over cache-busting weight copies. Returns (config, microseconds)."""
    n_copies = max(2, -(-int(1.0e9) // p.w.numel()))
    ps = [p] + [_clone(p) for _ in range(n_copies - 1)]
    x = torch.randn(M, p.K, device=p.w.device, dtype=dtype)
    y = torch.empty(M, p.N, device=p.w.device, dtype=dtype)
    cands = ((configs(p.K, p.G) if M <= 4 else []) + (mfma_configs(p.N, p.K, p.G) if M <= 64 else [])
             + ([dict(DENSE)] if M > 4 else []) + ([dict(AITER)] if aiter_usable(p, dtype) else []))
    if M > 256:
        reps = 5
    best = None
    for cfg in cands:
        for q in ps[:2]:
            matmul(x, q, y=y, config=cfg)  # warm-up
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for i in range(reps):
                matmul(x, ps[i % n_copies], y=y, config=cfg)
        g.replay(); torch.cuda.synchronize()
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t = float("inf")
        for _ in range(3):
            st.record(); g.replay(); en.record(); torch.cuda.synchronize()
            t = min(t, st.elapsed_time(en) / reps)
        if best is None or t < best[0]:
            best = (t, cfg)
    del ps
    return best[1], best[0] * 1e3


# ---------------------------------------------------------------- MFMA path, 4 < M <= 64
_LIB.w4a16_mfma.restype = ctypes.c_int
_LIB.w4a16_mfma.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 8 + [ctypes.c_void_p]


def mfma_configs(N, K, G):
    return [dict(TN=tn, WPB=wpb, nt=nt) for tn in (1, 2, 4, 8) for wpb in (4, 8, 16) for nt in (True, False)]


def default_mfma_config(M, N, K, G):
    return dict(TN=2 if N >= 8192 else 1, WPB=16 if K >= 4096 else 8, nt=True)


def mfma(x, p, y=None, config=None):
    """MFMA skinny GEMM for M <= 64 (K % 128 == 0, G % 128 == 0)."""
    M, K = x.shape
    assert x.dtype in (torch.bfloat16, torch.float16) and x.is_contiguous() and 1 <= M <= 64 and K == p.K
    cfg = config or default_mfma_config(M, p.N, p.K, p.G)
    if y is None:
        y = torch.empty((M, p.N), dtype=x.dtype, device=x.device)
    err = _LIB.w4a16_mfma(x.data_ptr(), p.w.data_ptr(), p.meta.data_ptr(), y.data_ptr(),
                          M, p.N, p.K, p.G, cfg["TN"], cfg["WPB"], int(cfg["nt"]), int(x.dtype == torch.float16),
                          torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"w4a16_mfma failed: hip error {err} (config {cfg})")
    return y


# ---------------------------------------------------------------- dense path, any M
_LIB.w4a16_dequant.restype = ctypes.c_int
_LIB.w4a16_dequant.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
DENSE = {"dense": True}


def dequant(p, dtype=torch.float16, out=None):
    """Dense [N, K] weight (fp16 or bf16) from the packed layout."""
    if out is None:
        out = torch.empty((p.N, p.K), dtype=dtype, device=p.w.device)
    err = _LIB.w4a16_dequant(p.w.data_ptr(), p.meta.data_ptr(), out.data_ptr(), p.N, p.K, p.G,
                             int(out.dtype == torch.float16), torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"w4a16_dequant failed: hip error {err}")
    return out


def dense(x, p, y=None):
    """Dequantize into a temporary, then a dense GEMM. For large M (prefill)."""
    wd = dequant(p, x.dtype)
    if y is None:
        return x @ wd.t()
    return torch.matmul(x, wd.t(), out=y)


# ---------------------------------------------------------------- AITER path (optional dependency)
AITER = {"aiter": True}
_aiter_fn = False  # False: not looked up yet; None: unavailable


def _aiter():
    global _aiter_fn
    if _aiter_fn is False:
        try:
            from aiter.ops.triton.gemm.basic.gemm_a16w4 import gemm_a16w4
            _aiter_fn = gemm_a16w4
        except Exception:
            _aiter_fn = None
    return _aiter_fn


def aiter_usable(p, dtype):
    return p.s is not None and p.s.dtype == dtype and _aiter() is not None


def aiter_gemm(x, p, y=None):
    out = _aiter()(x, p.w, p.s, p.z)
    if y is not None:
        y.copy_(out)
        return y
    return out


def matmul(x, p, y=None, config=None):
    """y = x @ dequant(W)^T, any M. The config picks the path; without one: GEMV for M <= 4,
    MFMA for M <= 64, dense above."""
    M = x.shape[0]
    if config is not None and config.get("dense"):
        return dense(x, p, y=y)
    if config is not None and config.get("aiter"):
        return aiter_gemm(x, p, y=y)
    if config is not None and "TN" in config:
        return mfma(x, p, y=y, config=config)
    if config is not None and "R" in config:
        return gemv(x, p, y=y, config=config)
    if M <= 4:
        return gemv(x, p, y=y)
    if M <= 64:
        return mfma(x, p, y=y)
    return dense(x, p, y=y)
