"""vLLM plugin: run int4-weight (W4A16) linear layers with our HIP kernels on MI300X (gfx942).

Enabled only when W4A16_HIP_PLUGIN=1 (so the same environment can run the stock baseline).
Loaded by vLLM in every process through the `vllm.general_plugins` entry point.

Covers AWQ (AutoAWQLinearMethod: 4-bit, zero points) and GPTQ (AutoGPTQLinearMethod: 4-bit symmetric,
desc_act=False; vLLM 0.34 rejects act-order checkpoints itself).

  * process_weights_after_loading: converts the checkpoint tensors to our layout (w [N, K/2] uint8 +
    packed bf16-scale/zero meta; plus scales/zeros in the activation dtype when AITER is installed, ~2% of
    the weight size), then frees the originals. Tunes a config per (shape, M bucket 1..16384, dtype),
    cached in a JSON file, and pre-compiles the AITER variants it picked.
  * apply: every M goes through the opaque custom op `w4a16::linear`, which picks the fastest measured path
    for that M at run time: our GEMV / MFMA kernels, dequantize + hipBLASLt GEMM, or AITER's gemm_a16w4
    (the kernel vllm-project/vllm#63280 selects on gfx942). The dispatch must be inside the op: vLLM
    compiles one graph for all batch sizes, so a Python branch on M is decided once at trace time.

Env: W4A16_HIP_DIR (folder with w4a16.py and libw4a16.so), W4A16_TUNE_CACHE.
"""
import json, logging, os, sys, threading

import torch

log = logging.getLogger("w4a16_vllm")
# Tuned batch sizes; a call with M tokens uses the config of the smallest bucket >= M (the last above it).
M_BUCKETS = (1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))  # editable install
_HIP_DIR = os.environ.get("W4A16_HIP_DIR", os.path.join(_REPO, "hip"))
_CACHE_PATH = os.environ.get("W4A16_TUNE_CACHE", os.path.join(_REPO, "vllm", "tune_cache.json"))
_CACHE_VERSION = 5  # bump when the candidate set changes (v5: tiled LDS-staged MFMA GEMM "GM" for 4 < M <= 256)
SILU_MAX_M = 4      # fused gate_up GEMV + SiLU-and-mul exists for M <= 4
_lock = threading.Lock()
_k = None          # the w4a16 module (lazy import)
_tuned = {}        # "v,N,K,G,M,dtype" -> config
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
    return f"v{_CACHE_VERSION},{N},{K},{G},{M},{str(dtype).replace('torch.', '')}"


def _config(N, K, G, M, dtype):
    b = next((b for b in M_BUCKETS if M <= b), M_BUCKETS[-1])
    cfg = _tuned.get(_key(N, K, G, b, dtype))
    if cfg is not None and "R" in cfg and M > 4:  # GEMV handles M <= 4 only
        cfg = None
    return cfg  # None -> w4a16.matmul's default for this M


# ------------------------------------------------------------------ custom op
@torch.library.custom_op("w4a16::linear", mutates_args=())
def w4a16_linear(x: torch.Tensor, w: torch.Tensor, meta: torch.Tensor, group_size: int,
                 s: torch.Tensor | None = None, z: torch.Tensor | None = None,
                 wt: torch.Tensor | None = None, mt: torch.Tensor | None = None) -> torch.Tensor:
    k = _kernels()
    N, K = w.shape[0], w.shape[1] * 2
    p = k.Prepared(w, meta, N, K, group_size, s, z, wt, mt)
    cfg = _config(N, K, group_size, x.shape[0], x.dtype)
    if cfg is not None and cfg.get("aiter") and not k.aiter_usable(p, x.dtype):
        cfg = {"dense": True}
    if cfg is not None and cfg.get("GM") and wt is None:  # tiled copy dropped (never picked at load)
        cfg = {"dense": True}
    return k.matmul(x, p, config=cfg)


@w4a16_linear.register_fake
def _(x, w, meta, group_size, s=None, z=None, wt=None, mt=None):
    return x.new_empty((x.shape[0], w.shape[0]))


def _silu_key(N, K, G, M, dtype):
    return "silu," + _key(N, K, G, M, dtype)


@torch.library.custom_op("w4a16::linear_silu", mutates_args=())
def w4a16_linear_silu(x: torch.Tensor, w: torch.Tensor, meta: torch.Tensor, group_size: int,
                      s: torch.Tensor | None = None, z: torch.Tensor | None = None,
                      wt: torch.Tensor | None = None, mt: torch.Tensor | None = None) -> torch.Tensor:
    """silu(x @ gate^T) * (x @ up^T) for a merged gate_up weight [2I, K]. Small M: one fused GEMV kernel
    when tuning found it faster; otherwise the tuned linear path followed by vLLM's silu_and_mul."""
    k = _kernels()
    N, K = w.shape[0], w.shape[1] * 2
    M = x.shape[0]
    p = k.Prepared(w, meta, N, K, group_size, s, z, wt, mt)
    if M <= SILU_MAX_M:
        cfg = _tuned.get(_silu_key(N, K, group_size, M, x.dtype))
        if cfg:
            return k.gemv_silu(x, p, cfg)
    y = w4a16_linear(x, w, meta, group_size, s, z, wt, mt)
    out = y.new_empty((M, N // 2))
    torch.ops._C.silu_and_mul(out, y)
    return out


@w4a16_linear_silu.register_fake
def _(x, w, meta, group_size, s=None, z=None, wt=None, mt=None):
    return x.new_empty((x.shape[0], w.shape[0] // 2))


# ------------------------------------------------------------------ checkpoint formats -> ours
def _unpack_cols(p):
    """int32 [..., C] -> uint8 [..., 8C]; nibble i of word c -> column 8c + i."""
    sh = torch.arange(0, 32, 4, dtype=torch.int32, device=p.device)
    return ((p.to(torch.int32).unsqueeze(-1) >> sh) & 0xF).reshape(*p.shape[:-1], p.shape[-1] * 8).to(torch.uint8)


def _pack_k(q):
    """q [N, K] uint8 nibbles -> [N, K/2] uint8, low nibble = even k."""
    return (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()


def awq_to_ours(qweight, scales, qzeros):
    """AWQ GEMM format: qweight [K, N/8] int32 (column order 0,4,1,5,2,6,3,7 in each word),
    qzeros [K/G, N/8], scales [K/G, N] -> (w [N, K/2], scales [N, K/G], zeros [N, K/G])."""
    K, N = qweight.shape[0], qweight.shape[1] * 8
    ng = scales.shape[0]
    order = torch.tensor((0, 4, 1, 5, 2, 6, 3, 7), device=qweight.device)
    q = _unpack_cols(qweight).view(K, N // 8, 8)[:, :, order].reshape(K, N).t()
    z = _unpack_cols(qzeros).view(ng, N // 8, 8)[:, :, order].reshape(ng, N).t().contiguous()
    return _pack_k(q), scales.t().contiguous(), z


def gptq_to_ours(qweight, scales):
    """GPTQ (symmetric, uint4b8): qweight [K/8, N] int32, nibble i of row r -> k = 8r + i; scales [K/G, N];
    zero point 8 -> (w [N, K/2], scales [N, K/G], zeros=None meaning 8)."""
    K8, N = qweight.shape
    sh = torch.arange(0, 32, 4, dtype=torch.int32, device=qweight.device)
    q = ((qweight.to(torch.int32).unsqueeze(1) >> sh.view(1, 8, 1)) & 0xF).reshape(K8 * 8, N).to(torch.uint8)
    return _pack_k(q.t()), scales.t().contiguous(), None


def _time_graph(fn, reps=20):
    fn(0); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(reps):
            fn(i)
    g.replay(); torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t = float("inf")
    for _ in range(3):
        st.record(); g.replay(); en.record(); torch.cuda.synchronize()
        t = min(t, st.elapsed_time(en) / reps * 1e3)
    return t


def _tune_silu(k, p, act_dtype):
    """For M <= SILU_MAX_M: store the fused gate_up+SiLU config if it beats tuned-linear + silu_and_mul,
    else an empty dict (meaning: unfused)."""
    import vllm._custom_ops  # noqa: F401  (registers torch.ops._C.silu_and_mul)
    new = False
    for M in range(1, SILU_MAX_M + 1):
        key = _silu_key(p.N, p.K, p.G, M, act_dtype)
        if key in _tuned:
            continue
        cfg, _ = k.tune_silu(p, M, dtype=act_dtype)
        n_copies = max(2, -(-int(1.0e9) // p.w.numel()))
        ps = [p] + [k._clone(p) for _ in range(n_copies - 1)]
        x = torch.randn(M, p.K, device=p.w.device, dtype=act_dtype)
        out = torch.empty(M, p.N // 2, device=p.w.device, dtype=act_dtype)
        gu = torch.empty(M, p.N, device=p.w.device, dtype=act_dtype)
        lcfg = _config(p.N, p.K, p.G, M, act_dtype)
        if lcfg is not None and lcfg.get("aiter") and not k.aiter_usable(p, act_dtype):
            lcfg = {"dense": True}

        def unfused(i):
            k.matmul(x, ps[i % n_copies], y=gu, config=lcfg)
            torch.ops._C.silu_and_mul(out, gu)

        def fused(i):
            k.gemv_silu(x, ps[i % n_copies], cfg, y=out)
        tu, tf = _time_graph(unfused), _time_graph(fused)
        _tuned[key] = cfg if tf < tu else {}
        log.info("w4a16: gate_up+silu N=%d K=%d M=%d: unfused %.1f us, fused %.1f us -> %s",
                 p.N, p.K, M, tu, tf, "fused" if tf < tu else "unfused")
        del ps
        new = True
    return new


def _prepare(w, s, z, act_dtype, gate_up=False):
    k = _kernels()
    p = k.prepare(w, s, z, keep_scales=act_dtype if k._aiter() is not None else None)
    if p.K % 128 or p.G % 128 or p.K % p.G:  # MFMA path needs K, G multiples of 128
        return None
    if p.N % 16 == 0:
        k.tile_for_gemm(p)  # GM candidates need the tiled copy; dropped below if no bucket picks GM
    new = False
    for M in M_BUCKETS:
        key = _key(p.N, p.K, p.G, M, act_dtype)
        if key not in _tuned:
            _tuned[key], us = k.tune(p, M, dtype=act_dtype)
            new = True
            log.info("w4a16: tuned N=%d K=%d M=%d %s -> %s (%.1f us)", p.N, p.K, M, act_dtype, _tuned[key], us)
    if not any((_tuned.get(_key(p.N, p.K, p.G, M, act_dtype)) or {}).get("GM") for M in M_BUCKETS):
        p.wt = p.mt = None
    else:
        k._gemm_scratch(p.w.device)  # split-K scratch allocated now, never during CUDA-graph capture
    _warm_aiter(k, p, act_dtype)
    if gate_up and p.N % 2 == 0:
        new = _tune_silu(k, p, act_dtype) or new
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


_warmed = set()


def _warm_aiter(k, p, dtype):
    """AITER's Triton kernel compiles per (config bucket, M == 1, M % 16 == 0): compile every variant a bucket
    that picked AITER can hit now, not in the middle of serving (CUDA graphs only cover decode sizes)."""
    prev = 0
    for b in M_BUCKETS:
        cfg = _tuned.get(_key(p.N, p.K, p.G, b, dtype))
        key = (p.N, p.K, p.G, b, dtype)
        if cfg and cfg.get("aiter") and key not in _warmed and k.aiter_usable(p, dtype):
            for M in sorted({prev + 1, b, max(prev + 1, b - 1)}):
                k.matmul(torch.zeros(M, p.K, device=p.w.device, dtype=dtype), p, config=cfg)
            _warmed.add(key)
        prev = b
    torch.cuda.synchronize()


def _install(layer, p, drop):
    """Attach our tensors to the layer and free the checkpoint tensors (names in `drop`)."""
    layer.w4a16_w = torch.nn.Parameter(p.w, requires_grad=False)
    layer.w4a16_meta = torch.nn.Parameter(p.meta, requires_grad=False)
    layer.w4a16_s = None if p.s is None else torch.nn.Parameter(p.s, requires_grad=False)
    layer.w4a16_z = None if p.z is None else torch.nn.Parameter(p.z, requires_grad=False)
    layer.w4a16_wt = None if p.wt is None else torch.nn.Parameter(p.wt, requires_grad=False)
    layer.w4a16_mt = None if p.mt is None else torch.nn.Parameter(p.mt, requires_grad=False)
    layer.w4a16_group = p.G
    for name in drop:
        if hasattr(layer, name):
            delattr(layer, name)
    torch.cuda.empty_cache()


def _act_dtype(layer, default):
    dt = getattr(layer, "params_dtype", None) or default
    return dt if dt in (torch.float16, torch.bfloat16) else torch.float16


def _apply_ours(layer, x, bias):
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    y = torch.ops.w4a16.linear(x2, layer.w4a16_w, layer.w4a16_meta, layer.w4a16_group,
                               layer.w4a16_s, layer.w4a16_z, layer.w4a16_wt, layer.w4a16_mt)
    if bias is not None:
        y = y + bias
    return y.reshape(*x.shape[:-1], layer.w4a16_w.shape[0])


def _is_4bit_layer(self, layer, fmt):
    """Global config says 4-bit; also check this layer's tensors (GPTQ `dynamic` rules can override bits)."""
    qc = self.quant_config
    if getattr(qc, "weight_bits", None) != 4:
        return False
    if fmt == "GPTQ" and not getattr(qc, "is_sym", False):  # asymmetric GPTQ: zero points not handled
        return False
    K, N = getattr(layer, "input_size_per_partition", None), getattr(layer, "output_size_per_partition", None)
    qw = layer.qweight
    if fmt == "AWQ":
        return qw.shape == (K, N // 8)
    return qw.shape == (K // 8, N)


def _patch_method(cls, convert, drop, fmt):
    orig_pw, orig_apply = cls.process_weights_after_loading, cls.apply

    def process_weights_after_loading(self, layer):
        p = None
        try:
            if _is_4bit_layer(self, layer, fmt):
                w, s, z = convert(layer)
                p = _prepare(w, s, z, _act_dtype(layer, layer.scales.dtype),
                             gate_up=str(getattr(layer, "prefix", "")).endswith("gate_up_proj"))
        except Exception as e:  # never break model loading: fall back to vLLM's kernel for this layer
            log.warning("w4a16: %s layer not converted (%s); using vLLM's path", fmt, e)
            p = None
        if p is None:
            return orig_pw(self, layer)
        _install(layer, p, drop)  # vLLM's own repacking (e.g. for Marlin-style kernels) is skipped
        if getattr(self, "kernel", None) is not None:
            # Detach vLLM's kernel object (one quant method per layer): its warm-up (e.g. vllm#63280's AITER
            # W4A16 warm-up) walks layers by kernel and would read the checkpoint tensors freed above.
            self.kernel = None

    def apply(self, layer, x, bias=None):
        if hasattr(layer, "w4a16_w"):
            return _apply_ours(layer, x, bias)
        return orig_apply(self, layer, x, bias)

    cls.process_weights_after_loading = process_weights_after_loading
    cls.apply = apply


def _patch_mlp(cls):
    """MLP forward: gate_up GEMV + SiLU-and-mul as one op (w4a16::linear_silu) when gate_up is ours."""
    orig = cls.forward

    def forward(self, x):
        gu = self.gate_up_proj
        if not hasattr(gu, "w4a16_w") or getattr(gu, "bias", None) is not None or \
                type(self.act_fn).__name__ != "SiluAndMul":
            return orig(self, x)
        x2 = x.reshape(-1, x.shape[-1]).contiguous()
        h = torch.ops.w4a16.linear_silu(x2, gu.w4a16_w, gu.w4a16_meta, gu.w4a16_group, gu.w4a16_s, gu.w4a16_z,
                                        gu.w4a16_wt, gu.w4a16_mt)
        h = h.reshape(*x.shape[:-1], h.shape[-1])
        out, _ = self.down_proj(h)
        return out

    cls.forward = forward


def _patch():
    from vllm.model_executor.layers.quantization import auto_awq, auto_gptq

    awq_convert = lambda l: awq_to_ours(l.qweight.data, l.scales.data, l.qzeros.data)  # noqa: E731
    _patch_method(auto_awq.AutoAWQLinearMethod, awq_convert, ("qweight", "qzeros", "scales"), "AWQ")
    # AWQ via the MPLinearKernel framework (CPU/XPU today; ROCm gfx942 + AITER with vllm#63280).
    # Same checkpoint tensors at load time, converted before vLLM repacks them.
    if hasattr(auto_awq, "AutoAWQMarlinLinearMethod"):
        _patch_method(auto_awq.AutoAWQMarlinLinearMethod, awq_convert, ("qweight", "qzeros", "scales"), "AWQ")

    def gptq_convert(l):
        return gptq_to_ours(l.qweight.data, l.scales.data)

    _patch_method(auto_gptq.AutoGPTQLinearMethod, gptq_convert, ("qweight", "qzeros", "scales"), "GPTQ")
    if os.environ.get("W4A16_FUSE_SILU", "1") == "1":
        from vllm.model_executor.models import llama, qwen2
        _patch_mlp(llama.LlamaMLP)
        _patch_mlp(qwen2.Qwen2MLP)
    _tag_compile_cache()
    log.warning("w4a16: HIP W4A16 kernels enabled for AWQ and GPTQ (4-bit) linear layers")


def _cache_tag():
    """Identifies the patched code: plugin source + the kernel library build."""
    import hashlib
    so = os.environ.get("W4A16_LIB") or os.path.join(_HIP_DIR, "libw4a16.so")
    st = os.stat(so) if os.path.exists(so) else None
    src = hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16]  # this file is traced into the graph
    return f"w4a16_vllm:src={src}:lib={st.st_size if st else 0}-{int(st.st_mtime) if st else 0}"


def _tag_compile_cache():
    """vLLM keys its torch.compile / AOT caches on its env vars and config, not on plugins. Without this,
    a run with the plugin silently reuses a graph compiled without it (calling vLLM's kernel)."""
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


def register():
    global _registered
    if os.environ.get("W4A16_HIP_PLUGIN") != "1" or _registered:
        return
    _registered = True
    _patch()
