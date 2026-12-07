# W4A16 kernels for MI300X

Int4-weight / fp16-activation (W4A16) GEMV and GEMM kernels for AMD MI300X (gfx942), plus an
out-of-tree vLLM plugin that uses them for AWQ and GPTQ models.

The plugin tunes each layer shape at load time and picks, per batch-size bucket, between:

- a HIP GEMV kernel (small M, decode),
- a HIP MFMA kernel (M up to 64),
- AITER's `gemm_a16w4`, when AITER is installed (it is the fastest option at medium M),
- int4 -> fp16 dequant + hipBLASLt (large M, prefill).

## Results

Serving throughput (output tok/s) against vLLM with AITER's W4A16 kernel (vllm-project/vllm#63280,
`VLLM_ROCM_USE_AITER=1`). Single MI300X, fp16, `vllm bench serve`, random 1024 in / 256 out:

| model | conc 1 | conc 4 | conc 16 | conc 64 |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct-AWQ   | 197 -> 279 (1.42x) | 741 -> 864 (1.17x) | 2109 -> 2314 (1.10x) | 3959 -> 4535 (1.15x) |
| Llama-3.1-8B-Instruct-AWQ | 183 -> 271 (1.48x) | 681 -> 789 (1.16x) | 1778 -> 1930 (1.09x) | 3245 -> 3705 (1.14x) |
| Llama-3.1-70B-Instruct-AWQ | 28 -> 56 (2.00x)  | 111 -> 150 (1.35x) | 257 -> 345 (1.34x)   | 415 -> 553 (1.33x)   |

Against stock vLLM 0.34 on ROCm (Triton AWQ/GPTQ kernels), the gain is 3-6x at concurrency 1.

Per layer against `gemm_a16w4`: 1.3-3.2x faster at M = 1-2, mostly 1.1-1.6x at M = 4-16, slower at
M = 32-128 (the plugin uses AITER there), 1.1-1.8x faster at M >= 256 via dequant + GEMM. Outputs match
AITER within 1.8e-3 relative error. WikiText-2 perplexity on Qwen2.5-7B-AWQ: 10.900 vs 10.911 for the
bf16-dequantized reference.

Full numbers, method and dead ends: [FINDINGS.md](FINDINGS.md). Raw results: `vllm/serve_results/`.
No matching H100 numbers are published yet; the plan for measuring them is in
[docs/H100_COMPARISON.md](docs/H100_COMPARISON.md).

## Usage

Tested with ROCm 7.1.1, vLLM 0.34.0, AITER 0.1.28 (optional), single GPU.

```bash
hip/build.sh                        # builds hip/libw4a16.so (hipcc, gfx942)
pip install -e vllm/plugin          # registers the vLLM plugin (editable: it finds hip/ from the repo)
W4A16_HIP_PLUGIN=1 VLLM_ROCM_USE_AITER=1 vllm serve <awq-or-gptq-model> --dtype float16
```

Without `W4A16_HIP_PLUGIN=1` the plugin does nothing, so the same environment runs stock vLLM.
The first start tunes every layer shape and caches the result in `vllm/tune_cache.json`
(`W4A16_TUNE_CACHE` to move it); later starts reuse it.

Supported: 4-bit AWQ, and 4-bit symmetric GPTQ without act-order. Other layers stay on vLLM's own path.

## Layout

| path | what |
|---|---|
| `hip/` | kernels (`w4a16_gemv.hip`, `w4a16_mfma.hip`, `w4a16_dequant.hip`), Python wrapper and tuner (`w4a16.py`), microbenchmarks; older kernel versions in `hip/history/` |
| `vllm/plugin/` | the vLLM plugin |
| `vllm/serve_bench.sh` | serving benchmark: `./serve_bench.sh MODEL TAG PLUGIN(0/1) "1 4 16 64"` |
| `vllm/kernel_vs_aiter.py` | per-layer timing against AITER |
| `e2e/` | standalone decode loop and perplexity check (no vLLM) |
| `gapcheck/` | the initial study: AITER/vLLM W4A16 kernels against the bandwidth roofline, ablation, counters |

## Known limitations

- gfx942 only. Not tested with tensor parallelism.
- Keeping scales for AITER costs extra memory (+2.1 GiB on Llama-70B, 39.4 vs 37.3 GiB), and
  first-start tuning adds time.
- The dequant kernel used for large M is about 4x slower than it should be.
- On SR-IOV virtual functions, vLLM 0.34 hangs probing the extensible KV cache; pass
  `--no-enable-extensible-kv-cache`.

## License

Apache-2.0, see [LICENSE](LICENSE).
