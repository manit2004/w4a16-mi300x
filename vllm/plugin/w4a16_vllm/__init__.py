"""vLLM plugin: run AWQ linear layers with our HIP W4A16 kernels for small batches.

Enabled only when W4A16_HIP_PLUGIN=1 (so the same environment can run the stock baseline).
Loaded by vLLM in every process through the `vllm.general_plugins` entry point.

What it does:
  * AutoAWQLinearMethod.process_weights_after_loading: converts the layer's AWQ tensors to our layout
    (w [N, K/2] uint8 + packed scale/zero meta) and tunes a kernel config per (shape, M bucket, dtype),
    cached in a JSON file.
  * AutoAWQLinearMethod.apply: for M <= W4A16_MAX_M tokens (default 16) calls our kernel through the
    torch custom op `w4a16::matmul` (traceable by torch.compile / CUDA graphs); otherwise falls back to
    vLLM's own AWQ path (prefill, large batches). The AWQ tensors are kept for that fallback.

Env: W4A16_HIP_DIR (folder with w4a16.py and libw4a16.so), W4A16_MAX_M, W4A16_TUNE_CACHE.
"""
import json, logging, os, sys, threading

import torch

log = logging.getLogger("w4a16_vllm")
MAX_M = int(os.environ.get("W4A16_MAX_M", "16"))
M_BUCKETS = [m for m in (1, 2, 3, 4, 8, 16, 32, 64) if m <= MAX_M]
_HIP_DIR = os.environ.get("W4A16_HIP_DIR", "/workspace/w4a16_gapcheck/hip")
_CACHE_PATH = os.environ.get("W4A16_TUNE_CACHE", "/workspace/w4a16_gapcheck/vllm/tune_cache.json")
_lock = threading.Lock()
_k = None          # the w4a16 module (lazy import)
_tuned = {}        # "N,K,G,M,dtype" -> config
_registered = False


def _kernels():
    global _k
    if _k is None:
        if _HIP_DIR not in sys.path:
            sys.path.insert(0, _HIP_DIR)
        import w4a16
        _k = w4a16
        if os.path.exists(_CACHE_PATH):
            try:
                _tuned.update(json.load(open(_CACHE_PATH)))
            except Exception:
                pass
    return _k


def _key(N, K, G, M, dtype):
    return f"{N},{K},{G},{M},{str(dtype).replace('torch.', '')}"


def _bucket(M):
    for b in M_BUCKETS:
        if M <= b:
            return b
    return M_BUCKETS[-1]


def _config(N, K, G, M, dtype):
    cfg = _tuned.get(_key(N, K, G, _bucket(M), dtype))
    if cfg is None:
        k = _kernels()
        cfg = k.default_config(M, N, K, G) if M <= 4 else k.default_mfma_config(M, N, K, G)
    return cfg


# ------------------------------------------------------------------ custom op
@torch.library.custom_op("w4a16::matmul", mutates_args=())
def w4a16_matmul(x: torch.Tensor, w: torch.Tensor, meta: torch.Tensor, group_size: int) -> torch.Tensor:
    k = _kernels()
    N, K = w.shape[0], w.shape[1] * 2
    p = k.Prepared(w, meta, N, K, group_size)
    return k.matmul(x, p, config=_config(N, K, group_size, x.shape[0], x.dtype))


@w4a16_matmul.register_fake
def _(x, w, meta, group_size):
    return x.new_empty((x.shape[0], w.shape[0]))


# The batch-size dispatch must happen at run time, inside an opaque op: vLLM compiles ONE graph for all
# batch sizes (symbolic M), so a Python `if M <= MAX_M` in apply() is decided once at trace time and the
# fallback branch gets baked in for every M.
@torch.library.custom_op("w4a16::awq_linear", mutates_args=())
def w4a16_awq_linear(x: torch.Tensor, w: torch.Tensor, meta: torch.Tensor, group_size: int,
                     qweight: torch.Tensor, scales: torch.Tensor, qzeros: torch.Tensor) -> torch.Tensor:
    M = x.shape[0]
    if M <= MAX_M:
        return w4a16_matmul(x, w, meta, group_size)
    from vllm import _custom_ops as ops  # vLLM's own AWQ path (same heuristic as AutoAWQLinearMethod)
    if M >= 256:
        return torch.matmul(x, ops.awq_dequantize(qweight, scales, qzeros, 0, 0, 0))
    return ops.awq_gemm(x, qweight, scales, qzeros, 8)


@w4a16_awq_linear.register_fake
def _(x, w, meta, group_size, qweight, scales, qzeros):
    return x.new_empty((x.shape[0], w.shape[0]))


# ------------------------------------------------------------------ AWQ conversion + tuning
def awq_to_ours(qweight, scales, qzeros):
    """AWQ GEMM-format tensors -> (w [N, K/2] uint8, scales [N, K/G], zeros [N, K/G] uint8)."""
    def unpack(p):
        sh = torch.arange(0, 32, 4, dtype=torch.int32, device=p.device)
        return ((p.to(torch.int32).unsqueeze(-1) >> sh) & 0xF).reshape(*p.shape[:-1], p.shape[-1] * 8).to(torch.uint8)
    K, N = qweight.shape[0], qweight.shape[1] * 8
    ng = scales.shape[0]
    order = torch.tensor((0, 4, 1, 5, 2, 6, 3, 7), device=qweight.device)
    q = unpack(qweight).view(K, N // 8, 8)[:, :, order].reshape(K, N).t()
    z = unpack(qzeros).view(ng, N // 8, 8)[:, :, order].reshape(ng, N).t().contiguous()
    return (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous(), scales.t().contiguous(), z


def _prepare_layer(layer, act_dtype):
    k = _kernels()
    w, s, z = awq_to_ours(layer.qweight.data, layer.scales.data, layer.qzeros.data)
    p = k.prepare(w, s, z)
    if p.K % 128 or p.G % 128:  # kernels need K, G multiples of 128 for the MFMA path; keep vLLM's path
        return None
    new = False
    for M in M_BUCKETS:
        key = _key(p.N, p.K, p.G, M, act_dtype)
        if key not in _tuned:
            _tuned[key], us = k.tune(p, M, dtype=act_dtype)
            new = True
            log.info("w4a16: tuned N=%d K=%d M=%d %s -> %s (%.1f us)", p.N, p.K, M, act_dtype, _tuned[key], us)
    if new:
        with _lock:
            try:
                merged = json.load(open(_CACHE_PATH)) if os.path.exists(_CACHE_PATH) else {}
            except Exception:
                merged = {}
            merged.update(_tuned)
            tmp = _CACHE_PATH + f".tmp{os.getpid()}"
            json.dump(merged, open(tmp, "w"), indent=0)
            os.replace(tmp, _CACHE_PATH)
    return p


def _cache_tag():
    """Identifies the patched code: plugin settings + the kernel library build."""
    so = os.environ.get("W4A16_LIB") or os.path.join(_HIP_DIR, "libw4a16.so")
    st = os.stat(so) if os.path.exists(so) else None
    import hashlib
    src = hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16]  # this file is traced into the graph
    return f"w4a16_vllm:max_m={MAX_M}:src={src}:lib={st.st_size if st else 0}-{int(st.st_mtime) if st else 0}"


def _tag_compile_cache():
    """vLLM keys its torch.compile / AOT caches on its env vars and config, not on plugins. Without this,
    a run with the plugin silently reuses a graph compiled without it (calling vLLM's AWQ kernel)."""
    import hashlib
    from vllm.compilation import backends, caching

    orig = caching.compute_env_and_config_hashes
    tag = _cache_tag()

    def compute_env_and_config_hashes(vllm_config):
        env_hash, config_hash, env_factors, config_factors = orig(vllm_config)
        env_hash = hashlib.sha256(f"{env_hash}|{tag}".encode()).hexdigest()[:len(env_hash)]
        env_factors = {**env_factors, "W4A16_VLLM_PLUGIN": tag}
        return env_hash, config_hash, env_factors, config_factors

    caching.compute_env_and_config_hashes = compute_env_and_config_hashes
    backends.compute_env_and_config_hashes = compute_env_and_config_hashes


def _patch():
    from vllm.model_executor.layers.quantization import auto_awq

    cls = auto_awq.AutoAWQLinearMethod
    orig_pw = cls.process_weights_after_loading
    orig_apply = cls.apply

    def process_weights_after_loading(self, layer):
        orig_pw(self, layer)
        act_dtype = layer.scales.dtype if layer.scales.dtype in (torch.float16, torch.bfloat16) else torch.float16
        try:
            p = _prepare_layer(layer, act_dtype)
        except Exception as e:  # never break model loading: fall back to vLLM's kernel for this layer
            log.warning("w4a16: layer not converted (%s); using vLLM's AWQ path", e)
            p = None
        if p is not None:
            layer.w4a16_w = torch.nn.Parameter(p.w, requires_grad=False)
            layer.w4a16_meta = torch.nn.Parameter(p.meta, requires_grad=False)
            layer.w4a16_group = p.G

    def apply(self, layer, x, bias=None):
        if hasattr(layer, "w4a16_w") and x.dtype == torch.float16:  # vLLM's AWQ fallback kernels are fp16-only
            x2 = x.reshape(-1, x.shape[-1]).contiguous()
            y = torch.ops.w4a16.awq_linear(x2, layer.w4a16_w, layer.w4a16_meta, layer.w4a16_group,
                                           layer.qweight, layer.scales, layer.qzeros)
            if bias is not None:
                y = y + bias
            return y.reshape(*x.shape[:-1], layer.w4a16_w.shape[0])
        return orig_apply(self, layer, x, bias)

    cls.process_weights_after_loading = process_weights_after_loading
    cls.apply = apply
    _tag_compile_cache()
    log.warning("w4a16: HIP W4A16 kernels enabled for AWQ layers with M <= %d", MAX_M)


def register():
    global _registered
    if os.environ.get("W4A16_HIP_PLUGIN") != "1" or _registered:
        return
    _registered = True
    _patch()
