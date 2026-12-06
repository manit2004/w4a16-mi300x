"""End-to-end batch-1 decode of Qwen2.5-7B-Instruct-AWQ with swappable W4A16 linear kernels.

Backends (same model code, same weights; only the quantized linear layers differ):
  bf16  : AWQ weights dequantized once to bf16, torch.matmul (hipBLASLt)
  vllm  : vLLM's awq_gemm_triton on the raw AWQ tensors (what vLLM runs for AWQ on ROCm, M < 256)
  aiter : AITER gemm_a16w4 (AWQ converted with AITER's awq_to_gemm_a16w4)
  hip   : our HIP W4A16 GEMV (same layout as aiter)

The decode step (embedding -> 28 layers -> lm_head -> argmax) is captured as one HIP graph with a
static KV cache, so timings exclude Python overhead. Each backend greedy-decodes the same prompt.

PYTHONPATH=pylib python qwen_decode.py [--backends bf16,vllm,aiter,hip] [--new-tokens 256] [--compile]
"""
import argparse, json, math, os, re, sys, time, types

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "hip"))
sys.path.insert(0, os.path.join(HERE, "pylib"))
from common import load_aiter, AITER_SRC  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/workspace/models/Qwen2.5-7B-Instruct-AWQ")
ap.add_argument("--backends", default="bf16,vllm,aiter,hip")
ap.add_argument("--new-tokens", type=int, default=256)
ap.add_argument("--max-len", type=int, default=512)
ap.add_argument("--compile", action="store_true", help="torch.compile the non-linear glue ops")
ap.add_argument("--prompt", default="Explain in a few paragraphs why the sky is blue.")
ap.add_argument("--out", default="e2e_results.json")
ap.add_argument("--ppl-windows", type=int, default=0,
                help="instead of timing decode: perplexity on N windows of --max-len tokens of WikiText-2 test")
ap.add_argument("--ppl-text", default="/workspace/data/wikitext/wikitext2_test.txt")
args = ap.parse_args()

DEV, DT = "cuda", torch.bfloat16
torch.manual_seed(0)

# ------------------------------------------------------------------ kernels
aiter_gemm, _ = load_aiter()


def awq_to_gemm_a16w4(qweight, scales, qzeros):
    """AWQ (GEMM format) -> AITER gemm_a16w4 layout. Same as aiter.ops.triton.utils.shuffle
    .awq_to_gemm_a16w4 (copied: importing that module pulls in aiter's C++ build system)."""
    def unpack(p):  # int32 (..., C) -> uint8 (..., 8C), nibble i of word c -> 8c + i
        sh = torch.arange(0, 32, 4, dtype=torch.int32, device=p.device)
        return ((p.to(torch.int32).unsqueeze(-1) >> sh) & 0xF).reshape(*p.shape[:-1], p.shape[-1] * 8).to(torch.uint8)
    K, N = qweight.shape[0], qweight.shape[1] * 8
    ng = scales.shape[0]
    order = torch.tensor((0, 4, 1, 5, 2, 6, 3, 7), device=qweight.device)
    q = unpack(qweight).view(K, N // 8, 8)[:, :, order].reshape(K, N).t()
    z = unpack(qzeros).view(ng, N // 8, 8)[:, :, order].reshape(ng, N).t().contiguous()
    w = (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()
    return w, scales.t().contiguous(), z

from w4a16 import gemv as hip_gemv, prepare as hip_prepare, tune as hip_tune  # noqa: E402
_HIP_TUNED = {}  # (N, K) -> best M=1 config, tuned once per shape


def load_vllm_awq():
    src_path = os.environ.get("VLLM_SRC", "/tmp/claude-0/s/110329902189/scratchpad/src/vllm")
    src = open(src_path + "/vllm/model_executor/layers/quantization/awq_triton.py").read()
    src = src.replace("from vllm.triton_utils import tl, triton", "import triton\nimport triton.language as tl")
    os.makedirs(os.path.join(HERE, "_extracted"), exist_ok=True)
    dst = os.path.join(HERE, "_extracted", "vllm_awq_triton.py")
    open(dst, "w").write("# AUTO-EXTRACTED from vLLM (Apache-2.0) by qwen_decode.py; do not edit\n" + src)
    sys.path.insert(0, os.path.dirname(dst))
    from vllm_awq_triton import awq_gemm_triton
    return awq_gemm_triton


vllm_awq_gemm = load_vllm_awq()

# ------------------------------------------------------------------ weights
from safetensors import safe_open  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

cfg = json.load(open(os.path.join(args.model, "config.json")))
H, I, L = cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"]
NH, NKV = cfg["num_attention_heads"], cfg["num_key_value_heads"]
HD = H // NH
G = cfg["quantization_config"]["group_size"]
EPS, THETA = cfg["rms_norm_eps"], cfg["rope_theta"]

idx = json.load(open(os.path.join(args.model, "model.safetensors.index.json")))["weight_map"]
files = {}
def T(name):
    f = idx[name]
    if f not in files:
        files[f] = safe_open(os.path.join(args.model, f), framework="pt", device="cuda")
    return files[f].get_tensor(name)

t0 = time.time()
backends = args.backends.split(",")


class QLinear:
    """Quantized linear built from one or more AWQ projections concatenated along N."""

    def __init__(self, prefixes, bias=False):
        qw = torch.cat([T(p + ".qweight") for p in prefixes], 1)  # [K, N/8] int32
        qz = torch.cat([T(p + ".qzeros") for p in prefixes], 1)   # [K/G, N/8] int32
        sc = torch.cat([T(p + ".scales") for p in prefixes], 1)   # [K/G, N] fp16
        self.bias = torch.cat([T(p + ".bias") for p in prefixes]).to(DT) if bias else None
        self.K, self.N = qw.shape[0], qw.shape[1] * 8
        w, ws, wz = awq_to_gemm_a16w4(qw, sc, qz)    # [N, K/2] u8, [N, K/G], [N, K/G] u8
        self.w, self.ws, self.wz = w.contiguous(), ws.to(DT).contiguous(), wz.to(torch.uint8).contiguous()
        if "hip" in backends:
            self.hp = hip_prepare(self.w, self.ws, self.wz)
            if (self.N, self.K) not in _HIP_TUNED:
                _HIP_TUNED[(self.N, self.K)] = hip_tune(self.hp, 1)[0]
            self.hcfg = _HIP_TUNED[(self.N, self.K)]
        if "vllm" in backends:
            self.qw, self.qz, self.sc = qw, qz, sc  # fp16: vLLM AWQ is fp16-only
        if "bf16" in backends:
            q = torch.stack([(w >> 0) & 0xF, (w >> 4) & 0xF], -1).reshape(self.N, self.K).float()
            z = self.wz.float().repeat_interleave(G, 1)
            s = ws.float().repeat_interleave(G, 1)               # fp16 scales, as in the checkpoint
            self.wbf = ((q - z) * s).to(DT).contiguous()          # [N, K]

    def __call__(self, x, backend):
        if backend == "hip":
            y = hip_gemv(x, self.hp, config=self.hcfg)
        elif backend == "aiter":
            y = aiter_gemm(x, self.w, self.ws, self.wz)
        elif backend == "vllm":
            y = vllm_awq_gemm(x, self.qw, self.sc, self.qz, 8)  # split_k_iters = pack_factor, as vLLM
        else:
            y = x @ self.wbf.t()
        return y if self.bias is None else y + self.bias


emb = T("model.embed_tokens.weight").to(DT)
lm_head = T("lm_head.weight").to(DT)
norm_w = T("model.norm.weight").to(DT)
layers = []
for l in range(L):
    p = f"model.layers.{l}"
    layers.append(dict(
        ln1=T(p + ".input_layernorm.weight").to(DT), ln2=T(p + ".post_attention_layernorm.weight").to(DT),
        qkv=QLinear([p + ".self_attn.q_proj", p + ".self_attn.k_proj", p + ".self_attn.v_proj"], bias=True),
        o=QLinear([p + ".self_attn.o_proj"]),
        gate_up=QLinear([p + ".mlp.gate_proj", p + ".mlp.up_proj"]),
        down=QLinear([p + ".mlp.down_proj"]),
    ))
files.clear()
torch.cuda.synchronize()
print(f"loaded {L} layers in {time.time() - t0:.0f}s; GPU mem {torch.cuda.memory_allocated() / 2**30:.1f} GiB")

# ------------------------------------------------------------------ model
inv_freq = 1.0 / (THETA ** (torch.arange(0, HD, 2, device=DEV).float() / HD))
ang = torch.arange(args.max_len, device=DEV).float()[:, None] * inv_freq[None, :]
COS = torch.cat([ang.cos(), ang.cos()], -1)  # [max_len, HD]
SIN = torch.cat([ang.sin(), ang.sin()], -1)
k_cache = torch.zeros(L, NKV, args.max_len, HD, device=DEV, dtype=DT)
v_cache = torch.zeros_like(k_cache)
ar = torch.arange(args.max_len, device=DEV)


def rmsnorm(x, w):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)).to(x.dtype) * w


def rope(x, cos, sin):  # x [heads, HD]
    x1, x2 = x[..., : HD // 2], x[..., HD // 2:]
    return (x.float() * cos + torch.cat([-x2, x1], -1).float() * sin).to(x.dtype)


def attn_block(qkv, l, pos):
    q = qkv[0, : NH * HD].view(NH, HD)
    k = qkv[0, NH * HD: (NH + NKV) * HD].view(NKV, HD)
    v = qkv[0, (NH + NKV) * HD:].view(NKV, HD)
    cos, sin = COS.index_select(0, pos), SIN.index_select(0, pos)
    q, k = rope(q, cos, sin), rope(k, cos, sin)
    k_cache[l].index_copy_(1, pos, k[:, None, :])
    v_cache[l].index_copy_(1, pos, v[:, None, :])
    qg = q.view(NKV, NH // NKV, HD).float()
    s = (qg @ k_cache[l].float().transpose(1, 2)) / math.sqrt(HD)  # [NKV, rep, max_len]
    s = s.masked_fill((ar > pos)[None, None, :], float("-inf"))
    o = torch.softmax(s, -1) @ v_cache[l].float()                  # [NKV, rep, HD]
    return o.reshape(1, NH * HD).to(qkv.dtype)


def mlp_act(gu):
    g, u = gu[:, :I], gu[:, I:]
    return (F.silu(g.float()) * u.float()).to(gu.dtype)


def add_norm(h, d, w):
    h = h + d
    return h, rmsnorm(h, w)


if args.compile:
    attn_block = torch.compile(attn_block, dynamic=False)
    mlp_act = torch.compile(mlp_act, dynamic=False)
    add_norm = torch.compile(add_norm, dynamic=False)
    rmsnorm = torch.compile(rmsnorm, dynamic=False)


def forward(tok, pos, backend):
    """One decode step for token tok [1] at position pos [1]; returns logits [1, vocab]."""
    h = emb.index_select(0, tok)                                      # [1, H]
    x = rmsnorm(h, layers[0]["ln1"])
    for l, Lw in enumerate(layers):
        qkv = Lw["qkv"](x, backend)
        a = attn_block(qkv, l, pos)
        h, x = add_norm(h, Lw["o"](a, backend), Lw["ln2"])
        d = Lw["down"](mlp_act(Lw["gate_up"](x, backend)), backend)
        nxt = layers[l + 1]["ln1"] if l + 1 < L else norm_w
        h, x = add_norm(h, d, nxt)
    return x @ lm_head.t()


def step(tok, pos, backend):
    return forward(tok, pos, backend).argmax(-1)


def linears_only(x_in, a_in, gu_in, backend):
    """Just the quantized linear layers of one decode step (for the time breakdown)."""
    for Lw in layers:
        Lw["qkv"](x_in, backend); Lw["o"](a_in, backend)
        Lw["gate_up"](x_in, backend); Lw["down"](gu_in, backend)


# ------------------------------------------------------------------ run
tok = Tokenizer.from_file(os.path.join(args.model, "tokenizer.json"))
chat = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{args.prompt}<|im_end|>\n<|im_start|>assistant\n")
prompt_ids = tok.encode(chat).ids
assert len(prompt_ids) + args.new_tokens <= args.max_len


def capture(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def set_dtype(dt):
    """Activation dtype of the whole model. vLLM's AWQ kernel is fp16-only (vLLM serves AWQ in fp16)."""
    global emb, lm_head, norm_w, k_cache, v_cache
    emb, lm_head, norm_w = emb.to(dt), lm_head.to(dt), norm_w.to(dt)
    k_cache, v_cache = k_cache.to(dt), v_cache.to(dt)
    for Lw in layers:
        Lw["ln1"], Lw["ln2"] = Lw["ln1"].to(dt), Lw["ln2"].to(dt)
        Lw["qkv"].bias = Lw["qkv"].bias.to(dt)


def run_ppl(be, ids, nwin):
    """Mean NLL over nwin non-overlapping windows of max_len tokens; token lookup and loss run in the graph."""
    W = args.max_len
    win = torch.zeros(W + 1, dtype=torch.long, device=DEV)
    pos_buf = torch.zeros(1, dtype=torch.long, device=DEV)
    nll = torch.zeros(1, dtype=torch.float64, device=DEV)

    def fn():
        t = win.index_select(0, pos_buf)
        tgt = win.index_select(0, pos_buf + 1)
        lg = forward(t, pos_buf, be).float()
        nll.add_((torch.logsumexp(lg, -1) - lg.gather(1, tgt[:, None])[:, 0]).double())
        pos_buf.add_(1)

    g = capture(fn)
    nll.zero_()
    for w in range(nwin):
        win[:W].copy_(torch.tensor(ids[w * W:(w + 1) * W], device=DEV))
        pos_buf.zero_()
        for _ in range(W - 1):  # predict tokens 1..W-1 of the window
            g.replay()
    torch.cuda.synchronize()
    return nll.item() / (nwin * (W - 1))


results = {}
if args.ppl_windows:
    text_ids = tok.encode(open(args.ppl_text).read()).ids
    assert len(text_ids) >= args.ppl_windows * args.max_len
    for be in backends:
        set_dtype(torch.float16 if be == "vllm" else DT)
        k_cache.zero_(); v_cache.zero_()
        t0 = time.time()
        m = run_ppl(be, text_ids, args.ppl_windows)
        results[be] = dict(nll=m, ppl=math.exp(m))
        print(f"[{be:5s}] perplexity {math.exp(m):.4f}  (mean NLL {m:.5f}, "
              f"{args.ppl_windows * (args.max_len - 1)} tokens, {time.time() - t0:.0f}s)", flush=True)
    json.dump(dict(args=vars(args), results=results), open(os.path.join(HERE, args.out), "w"), indent=1)
    print("saved", args.out)
    raise SystemExit

for be in backends:
    act_dt = torch.float16 if be == "vllm" else DT
    set_dtype(act_dt)
    k_cache.zero_(); v_cache.zero_()
    tok_buf = torch.zeros(1, dtype=torch.long, device=DEV)
    pos_buf = torch.zeros(1, dtype=torch.long, device=DEV)
    out_buf = torch.zeros(args.max_len, dtype=torch.long, device=DEV)

    def decode_fn():
        nxt = step(tok_buf, pos_buf, be)
        out_buf.index_copy_(0, pos_buf + 1, nxt)
        tok_buf.copy_(nxt)
        pos_buf.add_(1)

    g = capture(decode_fn)
    # prefill token by token through the same graph (forcing the prompt tokens)
    k_cache.zero_(); v_cache.zero_()
    for i, t in enumerate(prompt_ids):
        tok_buf.fill_(t); pos_buf.fill_(i)
        g.replay()
    # timed greedy decode
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.new_tokens):
        g.replay()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    gen = out_buf[len(prompt_ids): len(prompt_ids) + args.new_tokens].tolist()
    # breakdown: time of the quantized linears alone in one step
    xi = torch.randn(1, H, device=DEV, dtype=act_dt); ai = torch.randn(1, H, device=DEV, dtype=act_dt)
    gi = torch.randn(1, I, device=DEV, dtype=act_dt)
    gl = capture(lambda: linears_only(xi, ai, gi, be))
    torch.cuda.synchronize(); t1 = time.perf_counter()
    for _ in range(50):
        gl.replay()
    torch.cuda.synchronize()
    lin_ms = (time.perf_counter() - t1) / 50 * 1e3
    results[be] = dict(dtype=str(act_dt), tok_per_s=args.new_tokens / dt, ms_per_tok=dt / args.new_tokens * 1e3,
                       linear_ms=lin_ms, tokens=gen)
    print(f"[{be:5s} {str(act_dt)[6:]:8s}] {results[be]['tok_per_s']:7.1f} tok/s  {results[be]['ms_per_tok']:6.3f} ms/token  "
          f"(quantized linears alone: {lin_ms:6.3f} ms)", flush=True)
    del g, gl
    torch.cuda.empty_cache()

# ------------------------------------------------------------------ report
ref = backends[0]
print(f"\nGenerated text ({ref}):\n" + tok.decode(results[ref]["tokens"])[:600] + "\n")
for be in backends:
    a, b = results[ref]["tokens"], results[be]["tokens"]
    same = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a))
    print(f"{be:5s}: first {same}/{len(a)} tokens identical to {ref}")
for be in backends:
    if be != ref:
        print(f"\n--- {be} text:\n" + tok.decode(results[be]["tokens"])[:300])
json.dump(dict(args=vars(args), results=results), open(os.path.join(HERE, args.out), "w"), indent=1)
print("saved", args.out)
