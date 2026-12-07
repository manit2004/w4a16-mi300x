# W4A16 on MI300X: gap check and AITER profile (2026-12-06)

Hardware: 1x MI300X (gfx942, SR-IOV VF, 304 CUs), ROCm 7.1.1, torch 2.10, Triton 3.6.
Sources: vLLM and AITER `main` as of 2026-12-06. Synthetic weights, group 128, symmetric.
Roofline = (int4 weights + bf16 scales) / measured copy bandwidth (~3.9 TB/s).

## 1. Gap check (`gapcheck/bench.py`, `gapcheck/results.json`)
At M=1 (share of roofline):
- vLLM dense W4A16 (TritonW4A16LinearKernel): 2-13%, slower than BF16 on every shape.
- AITER `gemm_a16w4` (not used by vLLM's dense path): 19-42%, 1.1-1.8x faster than BF16.
- From M of about 64 upward, both are slower than BF16 hipBLASLt.

## 2. AITER profile, L70B gate_up (N=57344, K=8192), M=1
Kernel trace (`rocprofv3 --kernel-trace`): main kernel 141 us, split-K reduce 9 us; roofline 63 us.

Hardware counters (`gapcheck/counters.sh`; one counter per run, because combining them hung under SR-IOV):
- DRAM traffic is ideal. FETCH_SIZE equals weights plus scales (242 MB) after calibrating
  against a plain read of the same buffer; my per-dimension summing reports 2x. No over-fetch.
- VALU: 5.2 lane-ops per 4-bit value. Spread over all SIMDs, that is about 59 us of pure VALU
  work, as large as the memory floor. VALUBusy is about 50%.
- LDS: 0.56 lane-ops per value (Triton's layout shuffle from the unpack layout to the MFMA
  operand layout).

## 3. Ablation (`gapcheck/ablate.py`): same tiles, grid and config as AITER
| shape | roof | AITER | load only | load+unpack | full | FMA-GEMV (no MFMA) |
|---|---|---|---|---|---|---|
| L70B gate_up | 63 | 150 (42%) | 87 (72%) | 134 (47%) | 175 (36%) | 143 (44%) |
| L70B down | 32 | 84 (37%) | 35 (91%) | 74 (42%) | 97 (32%) | 74 (42%) |
| L8B gate_up | 16 | 39 (40%) | 19 (82%) | 38 (42%) | 43 (36%) | 38 (42%) |
| L8B o | 2.3 | 12 (18%) | 5.9 (38%) | 9.3 (24%) | 10 (22%) | 9.6 (23%) |

Conclusions:
1. **The bottleneck is the int4 -> bf16 dequant.** Load only reaches 72-91%; adding only the
   unpack drops it to about 45%. MFMA does not matter: removing it (GEMV) gives the same speed.
2. Memory access is fine: AITER's tiling can stream weights at 72-91% when it does not dequant.
3. Small shapes (<10 us) are bound by fixed overhead: even load only reaches 38-46%. Two
   launches (main kernel plus split-K reduce) and tail effects dominate.

## Design requirements for a faster kernel
- Dequant in about 1-2 VALU ops per value, not 5: magic-number int4->fp conversion
  (OR the nibbles into a float's mantissa, then one packed subtract or FMA), packed
  (`v_pk_*`) math, and folding the zero point into a per-group correction term.
- Store weights pre-shuffled offline so each lane's loaded bits already sit where the MFMA
  operand (or the GEMV lane) needs them: no LDS round-trip and no runtime permutes
  (the Marlin idea).
- Do the split-K reduction in the same kernel (atomics or a last-block reduce) to remove the
  second launch on small shapes.
- Triton could not express the first two; expect HIP or inline asm.

## 4. First HIP kernel (`hip/`), 2026-12-06
`hip/w4a16_gemv.hip`: GEMV for M=1..4, AITER weight layout, symmetric or with zero points,
fp16 magic-number dequant + `v_dot2_f32_f16`, full K per block (one launch, no split-K).
Build `hip/build.sh`; benchmark `hip/bench_hip.py` (best of R x KT x non-temporal per shape).
Correct on all shapes, M=1..4, both symmetric and with zero points (worst relative error 1.7e-3).

| | M=1 share of roofline | M=1 vs AITER | M=4 vs AITER |
|---|---|---|---|
| Llama-8B shapes | 35-58% | 1.44-1.95x | 0.98-1.19x |
| Llama-70B shapes | 54-71% | 1.71-1.97x | 1.03-1.14x |

Open items: M=1 is still below the 72-91% load-only ceiling. M=2-4 gain little, because the dot cost
grows with M, so M >= 4 needs an MFMA path with pre-shuffled weights. Small shapes are latency-bound.
x is converted to fp16 (fails if |x| > 65504).

## 5. End to end: Qwen2.5-7B-Instruct-AWQ, batch 1 decode (`e2e/qwen_decode.py`), 2026-12-06
Minimal Qwen2 decoder, static KV cache, the whole decode step in one HIP graph, 256 greedy tokens.
Only the quantized linear kernels differ. vLLM's AWQ kernel is fp16-only, so that run uses fp16.

| backend | tok/s (glue fused with torch.compile) | tok/s (unfused glue) | quantized linears per token |
|---|---|---|---|
| vLLM awq_gemm_triton (fp16) | 51 | 43 | 14.4 ms |
| BF16 dequantized, hipBLASLt | 120 | 84 | 4.1 ms |
| AITER gemm_a16w4 | 135 | 95 | 3.2 ms |
| **ours (hip/)** | **179** | **118** | **2.3 ms** |

- Ours: 1.33x AITER, 1.5x BF16, 3.5x vLLM's AWQ path end to end (compiled glue).
- Glue (norms, RoPE, attention, bf16 lm_head) still costs about 3.3 ms per token here, more than a
  production engine would spend. With roughly 1 ms of glue, the gap over AITER would be larger
  (about 3.3 vs 4.2 ms per token).
- Output is coherent for every backend. Greedy text diverges from the BF16 reference after 28-124
  tokens through word choices ("such as" vs "like"), from rounding differences: AITER and ours use
  bf16 scales, the checkpoint has fp16. A perplexity comparison is still to do.

## 6. Quality: WikiText-2 perplexity (`e2e/qwen_decode.py --ppl-windows 16`), Qwen2.5-7B-AWQ
16 windows of 512 tokens (8,176 predicted tokens): BF16 reference 10.911, ours 10.900, AITER 10.909,
vLLM AWQ (fp16) 10.886. All within 0.25%, which is rounding noise; storing scales as bf16 costs nothing measurable.

## 7. GEMV v2 and v3 (`hip/w4a16_gemv.hip`; v1 and v2 kept in `hip/history/`)
Our v1 kernel profiled at 3.15 VALU lane-ops per value (VALUBusy about 50%). In the main loop:
- `(w & mask) | magic` compiled to v_and + v_or: a gfx9 VOP3 takes at most one SGPR or literal.
  Forced a single `v_and_or_b32` with inline asm (mask in an SGPR, magic in a VGPR).
- Per-thread 64-bit address math. The row index is wave-uniform (readfirstlane), so v3 uses buffer
  loads with the row offset in an SGPR.
- v2 and v3: removed the per-pair `v_pk_add` (zero point): accumulate (1024+q)*x and subtract
  (1024+z)*sum(x) once per 32-value chunk.
- v3: scale and zero packed into one uint32 per group (`prepare()`), halving metadata loads.
Main-loop VALU per value: 2.9 (v1) -> 1.98 (v2). M=1 share of roofline (v1 -> v3):
L70B gate_up 71 -> 88%, down 68 -> 76%, o 54 -> 63%, qkv 56 -> 58%; L8B gate_up 58 -> 69%.
v3 vs AITER: M=1 1.54-2.28x, M=2 1.29-1.88x, M=4 1.06-1.28x (`hip/bench_hip_v3.json`).

End to end (Qwen2.5-7B-AWQ, batch 1, compiled glue): v3 194 tok/s, AITER 138, BF16 120.
Quantized linears per token: 1.71 ms (v3), 3.20 ms (AITER).

## 8. MFMA kernel for 4 < M <= 64 (`hip/w4a16_mfma.hip`, `hip/bench_mfma.py`)
v_mfma_f32_16x16x16f16, no weight pre-shuffle: the same (k_i, k_{i+4}) pair order is used for the
weights and the activations, because the MFMA only needs A and B to agree on k order. Waves split K;
partial sums are combined with LDS atomics (one launch). Correct for M = 1..64, all configs (1.7e-3).
- M=8: beats AITER on 7 of 8 shapes (up to 1.38x) and BF16 on all (up to 2.3x).
- M=16: mixed, 0.85-1.29x AITER.
- M=32-64: loses to AITER and BF16 (0.5-0.85x). Interleaving independent MFMA chains changed nothing,
  so the cause is structural: every block re-reads and re-converts all of x (at M=64, x traffic from
  L2 is about 8x the weight traffic), and small-N layers get too few waves. The fix is a real GEMM
  tiling (x staged in LDS and shared by waves that split N, plus split-K across blocks with an
  in-kernel last-block reduction).
  Until then, dispatch: M <= 4 GEMV, 5 <= M <= 16 MFMA (per-shape tuned), M > 16 AITER.

## 9. The true bandwidth ceiling, and where v3-v5 stand (`hip/readbw.py`)
A tuned pure-read HIP kernel (16-byte buffer loads, non-temporal, cycling through 4 GiB so the
Infinity Cache cannot help) reaches **5.0 TB/s** on large buffers (95% of the 5.3 TB/s spec). The
3.9 TB/s copy number used as "100%" in the tables above is not the ceiling, so those percentages
overstate how close we are. Achievable read rate by size: 235 MB 4.96 TB/s, 117 MB 4.76, 59 MB 4.41,
34 MB 4.09, 29 MB 3.98, 8 MB 2.56 (fixed launch/ramp costs dominate small reads).

M=1 against the read floor for the same bytes (weights + scales): L70B gate_up about 68-73%,
L70B down 67%, L70B o 61%, L8B gate_up 61%, L8B down 58%, L8B o 59%.

What was tried:
- Load-only variant of our kernel (same grid and loads, no math) reaches the read floor
  (L70B gate_up 48.7 us vs 48.8 floor). Memory access is not the limit; arithmetic that does not
  overlap with the loads is.
- v4: one shift per dword (high nibbles or-ed unshifted into the mantissa as 1024 + 16 q): within
  noise of v3.
- v5: software-pipelined prefetch (`pf` config): helps long-K layers (L70B down 41.6 -> 38.2 us, M=1;
  2.2x AITER), neutral elsewhere.
- Forcing 6-8 waves per SIMD on R=8 (`W4A16_WPE`): register spills, 30-70% slower. Left off.
Run-to-run noise on this virtualized GPU is about 5%.

Next levers: activations pre-converted to the fp16 pair layout (plus per-chunk sums) by the
producing op (RMSNorm or SiLU*mul), which removes the per-thread x conversion and its registers;
fusing or overlapping the small per-token kernels in the engine (small layers are latency-bound,
and 8 MB reads only reach 2.6 TB/s even with no math).

## 10. vLLM integration (`vllm/plugin`, `vllm/bench_vllm.py`), 2026-12-06

vLLM 0.34.0 (ROCm 10 wheels, torch 2.13), Qwen2.5-7B-Instruct-AWQ, fp16, torch.compile + FULL cudagraphs,
greedy, 256 output tokens; decode ms/token with prefill subtracted.

| batch | stock vLLM (Triton AWQ) | vLLM + w4a16 plugin | speedup |
|---|---|---|---|
| 1 | 88.7 tok/s (11.28 ms) | **317.3 tok/s (3.15 ms)** | **3.6x** |
| 4 | 345.0 tok/s total (11.60 ms) | **847.4 tok/s total (4.72 ms)** | **2.5x** |
| 8 | 689.1 tok/s total (11.61 ms) | **1827.2 tok/s total (4.38 ms)** | **2.65x** |

Output (batch 1): identical to stock vLLM for the first 124 tokens (176 at batch 4, 246 at batch 8), then a near-tie greedy flip; text stays coherent
(our kernel stores scales as bf16: 1.9e-3 relative difference per layer vs vLLM's kernel; WikiText-2
perplexity parity was shown in section 6).

The plugin is a `vllm.general_plugins` entry point (`pip install -e vllm/plugin`, enable with
`W4A16_HIP_PLUGIN=1`). It patches `AutoAWQLinearMethod`: converts each layer's AWQ tensors to our layout at load
time, autotunes per (shape, M bucket) into `vllm/tune_cache.json`, and routes M <= 16 to our kernels; larger M
(prefill, big batches) uses vLLM's AWQ path. The AWQ tensors are kept for that fallback (extra ~weight-size memory).

Batch 8 (MFMA kernel) is faster per step than batch 4 (GEMV kernel at M=4): the M=4 bucket should also try the
MFMA kernel when tuning (`tune()` only tries GEMV configs for M <= 4). Stock vLLM's step time is flat at
~11.6 ms from batch 1 to 8: its Triton AWQ kernel, not memory traffic, sets the decode speed.

Pitfalls found (each silently produced "plugin on" runs that were really stock vLLM):
1. vLLM's torch.compile / AOT cache key covers vLLM env vars and config, not plugins: a plugin run loaded the
   graph compiled by the stock run. The plugin now adds a tag (plugin source hash, MAX_M, kernel .so build) to
   the cache hash.
2. vLLM compiles one graph for all batch sizes (symbolic M), so a Python `if M <= 16` in `apply()` is decided
   at trace time and the fallback was baked in for every M. The M dispatch now lives inside an opaque custom op
   (`torch.ops.w4a16.awq_linear`). Check: the compiled `computation_graph.py` calls `w4a16.awq_linear` in all
   112 linear layers and contains no Triton AWQ kernel.

Environment notes for this SR-IOV MI300X: `enable_extensible_kv_cache=False` is required (its VMM probe hangs);
the venv must be on local disk (`/workspace` MooseFS stalls installs) with only gfx942 device packages
(`/workspace/vllm_env/run.sh`); bench script needs a `__main__` guard (vLLM spawns its engine).

## 11. Plugin v2 + online serving benchmark (in progress), 2026-12-06

Plugin v2 (`vllm/plugin`):
- All M go through the opaque op `w4a16::linear`: GEMV / MFMA for small M, and a new dense path
  (`hip/w4a16_dequant.hip`: unpack int4 -> fp16/bf16, then hipBLASLt GEMM) for prefill and M > 64.
  Tuning per M bucket (1,2,3,4,8,16,32,64) now also tries MFMA for M <= 4 and dense for M <= 64.
- vLLM's checkpoint tensors are freed after conversion: model memory 5.35 GiB vs 5.29 GiB stock
  (was ~2x before). No dependency on vLLM's AWQ kernel any more.
- GPTQ support (4-bit symmetric, desc_act=False; vLLM 0.34 itself rejects act-order checkpoints).
  Stock vLLM runs GPTQ on ROCm with `TritonW4A16LinearKernel`. Layers that are not plain 4-bit
  (asymmetric GPTQ, `dynamic` 8-bit overrides) stay on vLLM's path.
- Eager check, Qwen2.5-7B AWQ and GPTQ: 112/112 linear layers on our kernels, checkpoint tensors gone,
  same answer as stock.

Serving (`vllm/serve_bench.sh`): `vllm serve` (fp16, torch.compile + cudagraphs) + `vllm bench serve`,
random prompts 1024 in / 256 out, ignore_eos, 8 x concurrency prompts (min 32). Medians.

Qwen2.5-7B-Instruct-AWQ:

| concurrency | stock tok/s | plugin tok/s | speedup | TPOT stock -> plugin | TTFT stock -> plugin | ITL p99 stock -> plugin |
|---|---|---|---|---|---|---|
| 1  | 86   | **269**  | 3.1x  | 11.42 -> 3.48 ms | 60 -> 62 ms   | 11.9 -> 3.9 ms   |
| 4  | 340  | **828**  | 2.4x  | 11.57 -> 4.66 ms | 51 -> 45 ms   | 13.4 -> 6.4 ms   |
| 16 | 1207 | **2267** | 1.9x  | 11.92 -> 5.60 ms | 271 -> 298 ms | 14.7 -> 7.6 ms   |
| 64 | 2510 | **3598** | 1.43x | 18.54 -> 14.77 ms | 599 -> 535 ms | 220 -> 103 ms   |

Qwen2.5-7B-Instruct-GPTQ-Int4 (stock: vLLM `TritonW4A16LinearKernel`):

| concurrency | stock tok/s | plugin tok/s | speedup | TPOT stock -> plugin | TTFT stock -> plugin | ITL p99 stock -> plugin |
|---|---|---|---|---|---|---|
| 1  | 46   | **278**  | 6.0x  | 21.59 -> 3.36 ms  | 78 -> 60 ms    | 23.1 -> 3.7 ms  |
| 4  | 182  | **802**  | 4.4x  | 21.70 -> 4.48 ms  | 74 -> 43 ms    | 23.2 -> 6.2 ms  |
| 16 | 601  | **2315** | 3.9x  | 24.70 -> 5.47 ms  | 507 -> 296 ms  | 26.4 -> 7.3 ms  |
| 64 | 1948 | **3635** | 1.87x | 27.56 -> 14.61 ms | 1313 -> 564 ms | 77.0 -> 126.9 ms |

With the plugin GPTQ and AWQ run at the same speed (same kernels); stock vLLM's GPTQ path is ~2x slower
than its AWQ path. Regression: ITL p99 at concurrency 64 (77 -> 127 ms): decode steps that share a batch
with a new prompt go through the dense path (full-weight dequant + GEMM) and stall longer than stock.

Llama-3.1-8B-Instruct-AWQ:

| concurrency | stock tok/s | plugin tok/s | speedup | TPOT stock -> plugin | TTFT stock -> plugin | ITL p99 stock -> plugin |
|---|---|---|---|---|---|---|
| 1  | 80   | **278**  | 3.5x  | 12.24 -> 3.37 ms  | 65 -> 60 ms   | 12.7 -> 3.7 ms   |
| 4  | 315  | **801**  | 2.5x  | 12.55 -> 4.84 ms  | 53 -> 41 ms   | 13.1 -> 5.5 ms   |
| 16 | 1069 | **2090** | 2.0x  | 13.53 -> 6.10 ms  | 322 -> 341 ms | 17.9 -> 8.2 ms   |
| 64 | 2865 | 3065     | 1.07x | 20.07 -> 19.18 ms | 524 -> 570 ms | 150.5 -> 190.7 ms |

Summary across models: 3-6x at concurrency 1, 2-4x at 4-16; at concurrency 64 the gain shrinks
(1.07-1.87x) and tail latency can get worse. Likely cause: mixed decode + new-prompt batches of
65-255 tokens go through the dense path (full fp16 dequant of every weight, every such step), where
stock vLLM uses a fused int4 kernel. Next kernel work: a fused int4 GEMM for medium M (65-255).

Llama-3.1-70B-Instruct-AWQ (37 GiB of weights on one MI300X; read floor ~7.5 ms/token):

| concurrency | stock tok/s | plugin tok/s | speedup | TPOT stock -> plugin | TTFT stock -> plugin | ITL p99 stock -> plugin |
|---|---|---|---|---|---|---|
| 1  | 10  | **45**  | 4.5x | 100.06 -> 17.82 ms | 347 -> 360 ms   | 411 -> 161 ms |
| 4  | 42  | **148** | 3.5x | 92.51 -> 26.58 ms  | 300 -> 127 ms   | 110 -> 29 ms  |
| 16 | 143 | **330** | 2.3x | 100.82 -> 36.41 ms | 3100 -> 3725 ms | 421 -> 51 ms  |
| 64 | 405 | **486** | 1.2x | 128.75 -> 103.07 ms | 7830 -> 6122 ms | 354 -> 382 ms |

Stock vLLM's AWQ kernel runs 70B decode at ~100 ms/token, ~13x the weight-read time; ours at 17.8 ms
(~42% of the read floor). Same pattern as the 8B models at high concurrency, larger: TTFT +20% at
concurrency 16 and only 1.2x at 64, because every mixed prefill+decode batch (M > 64) dequantizes all
70B weights to fp16 (~140 GB of traffic per such step). A fused int4 GEMM for M 65-255 (or routing that
range to AITER) is the top fix.

Open: TTFT at concurrency 16 is ~10% worse (mixed prefill+decode batches in the dense path's weakest
range) for AWQ; ITL p99 at concurrency 64 for GPTQ; M=4 step time did not improve with MFMA as a tuning candidate (4.66 ms vs 4.72 before).

## 12. Against AITER gemm_a16w4 (vllm-project/vllm#63280), hybrid plugin, 2026-12-06

Open PR vllm-project/vllm#63280 adds `AiterW4A16LinearKernel` (AITER's Triton `gemm_a16w4`) as the W4A16
kernel for GPTQ/AWQ/compressed-tensors on gfx942 when `VLLM_ROCM_USE_AITER=1`; it also routes AWQ through
`AutoAWQMarlinLinearMethod`. Once merged, AITER is the baseline on MI300X. Applied to our vLLM 0.34 install
for testing (code files only; one list hunk added by hand: AITER ahead of Triton in the ROCm kernel order).

Per layer (`vllm/kernel_vs_aiter.py`, AITER 0.1.28, fp16, same packed tensors; our output within 1.8e-3 of
AITER's). Speedup of ours over AITER (> 1: ours faster; M <= 4 GEMV, <= 64 MFMA, else dense):

| layer | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 1024 |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen7b qkv       | 2.06 | 1.80 | 1.38 | 1.36 | 1.09 | 0.82 | 0.66 | 0.46 | 0.63 | 1.00 |
| qwen7b o         | 2.67 | 2.21 | 1.67 | 1.68 | 1.22 | 0.75 | 0.65 | 0.45 | 0.59 | 0.98 |
| qwen7b gate_up   | 1.81 | 1.30 | 0.97 | 0.98 | 0.86 | 0.66 | 0.60 | 0.59 | 0.66 | 0.97 |
| qwen7b down      | 1.82 | 1.72 | 1.49 | 1.30 | 1.00 | 0.81 | 0.56 | 0.76 | 1.00 | 1.47 |
| llama8b qkv      | 1.97 | 1.66 | 1.09 | 1.26 | 1.18 | 0.81 | 0.68 | 0.58 | 0.79 | 1.25 |
| llama8b gate_up  | 1.85 | 1.52 | 1.10 | 1.44 | 1.20 | 0.79 | 0.67 | 0.72 | 1.09 | 1.26 |
| llama8b down     | 2.10 | 1.74 | 1.39 | 1.18 | 1.02 | 0.76 | 0.57 | 0.83 | 1.06 | 1.26 |
| llama70b qkv     | 2.15 | 1.97 | 1.08 | 1.04 | 0.90 | 0.77 | 0.89 | 0.86 | 1.24 | 1.76 |
| llama70b o       | 2.51 | 1.99 | 1.59 | 1.47 | 1.28 | 0.86 | 0.81 | 0.79 | 1.19 | 1.63 |
| llama70b gate_up | 2.13 | 1.71 | 1.42 | 1.35 | 1.28 | 1.14 | 0.96 | 0.84 | 1.19 | 1.49 |
| llama70b down    | 3.18 | 1.99 | 1.61 | 1.64 | 1.43 | 0.81 | 0.71 | 0.68 | 1.11 | 1.37 |

Ours wins 1.3-3.2x at M = 1-2 (every layer) and mostly 1.1-1.6x at 4-16; AITER wins at 32-128 (our MFMA
kernel's weak range, and the dense path's dequant, ~4x slower than it should be); our dense path beats
AITER 1.1-1.8x at 256-1024 (AITER is weak on large M with long K).

Hybrid (plugin v3): AITER is one more tuning candidate (`hip/w4a16.py`: optional `AITER` path, `Prepared`
keeps scales/zeros in the activation dtype, ~2% of the weight size); buckets now 1..16384; the plugin
pre-compiles every AITER variant it picked and detaches vLLM's kernel object on layers it converts (else
#63280's warm-up reads the freed checkpoint tensors: first hybrid server crashed on that). Qwen qkv check:
picks GEMV at M=1, MFMA at 4-16, AITER at 32-128, dense at 1024.

Serving, `VLLM_ROCM_USE_AITER=1` + #63280 (stock = AITER everywhere), same setup as section 11.
Stock+AITER Qwen-7B: 197 / 741 / 2109 / 3959 tok/s at concurrency 1 / 4 / 16 / 64 vs 86 / 340 / 1207 /
2510 for the Triton default: AITER roughly doubles stock vLLM, so it, not Triton, is the baseline to beat.

Output tok/s, stock+AITER -> hybrid plugin (+AITER for attention/norms), speedup in brackets:

| model | c=1 | c=4 | c=16 | c=64 |
|---|---|---|---|---|
| Qwen2.5-7B AWQ  | 197 -> 279 (1.42x) | 741 -> 864 (1.17x) | 2109 -> 2314 (1.10x) | 3959 -> 4535 (1.15x) |
| Llama-3.1-8B AWQ | 183 -> 271 (1.48x) | 681 -> 789 (1.16x) | 1778 -> 1930 (1.09x) | 3245 -> 3705 (1.14x) |
| Llama-3.1-70B AWQ | 28 -> 56 (2.00x) | 111 -> 150 (1.35x) | 257 -> 345 (1.34x) | 415 -> 553 (1.33x) |

TTFT p50 / ITL p99, stock+AITER -> hybrid:

| model | c=1 | c=16 | c=64 |
|---|---|---|---|
| Qwen-7B   | 59 -> 60 ms / 5.5 -> 3.7 ms   | 385 -> 313 ms / 7.5 -> 8.0 ms   | 637 -> 603 ms / 195 -> 96 ms |
| Llama-8B  | 67 -> 60 ms / 5.7 -> 3.7 ms   | 352 -> 272 ms / 10.0 -> 12.9 ms | 841 -> 598 ms / 120 -> 114 ms |
| Llama-70B | 513 -> 357 ms / 34.9 -> 16.9 ms | 7.1 -> 2.1 s / 42.0 -> 35.8 ms | 16.0 -> 7.9 s / 94 -> 386 ms |

The hybrid beats vLLM+AITER at every model and concurrency: 1.4-2.0x at single-user decode, 1.1-1.35x under
load, and much lower TTFT on 70B (dense prefill path). Hybrid at c=1 also beats plugin v2 on the Triton
default (70B: 56 vs 45 tok/s) and removes v2's ITL spikes. 70B at c=64 ITL p99 386 vs 94 ms looked like a
regression; it is not. Re-run with `BENCH_EXTRA=--save-detailed` (serve_results/llama70b_detail_*), all
130,560 token gaps per run: the distribution is bimodal, ~98.8% at 63 ms (decode steps, identical for both)
and ~1.2% at 0.5-7.6 s (steps carrying up to 16,384 prefill tokens, max_num_batched_tokens). Nothing in
150-500 ms, so no mid-serving compiles. p99 sits right on the edge of the stall fraction and flips between
runs: this re-run gives p99 635 ms stock vs 675 ms hybrid. What matters is the stall size: max gap 7.6 s
stock vs 4.5 s hybrid, p99.9 7.5 s vs 4.4 s, stalls are 48% vs 35% of all waiting time. Throughput in the
re-run was lower for both (348 vs 483 tok/s, 1.39x; first run 415 vs 553, 1.33x): run-to-run variance,
ratio holds.

## 13. Toward beating H100 SXM: decode profile, GEMV limits, fusion (2026-12-07)

New machine (same SKU: 1x MI300X SR-IOV VF), new venv: vLLM 0.34.0+rocm100 wheels (bundled ROCm 10 runtime,
torch 2.13, AITER 0.1.28.post1), #63280 applied. Baseline reproduced within 3% (Qwen-7B AWQ, stock+AITER
202 / 722 / 2114 / 4078 tok/s, hybrid 280 / 871 / 2317 / 4476 at c = 1 / 4 / 16 / 64;
`serve_results/repro_qwen7b_aiter_*`).

Target (H100 SXM, 3.35 TB/s): batch-1 weight-read caps are ~650 tok/s (Llama-8B AWQ) and ~81 tok/s (70B AWQ).
MI300X caps ~1090 and ~135. We were at 271 and 56-59.

### Where a decode step goes (`vllm/profile_decode.py` + `rocprofv3 --kernel-trace` + `vllm/trace_breakdown.py`)
Batch 1, 1024-token prompt, plugin v3 + AITER:

| | Qwen2.5-7B AWQ (3.14 ms/step) | Llama-3.1-70B AWQ (16.8 ms/step) |
|---|---|---|
| our int4 GEMVs | 43% (112 kernels) | 72% (288 kernels) |
| attention (2 kernels/layer) | 12% | 8% |
| rope / qkv glue (Triton) | 12% | 5% |
| add + RMSNorm (2/layer) | 8% | 5% |
| lm_head (fp16, hipBLASLt wvSplitK) | 6% (4.8 TB/s: at the floor) | 3% |
| KV-cache write, SiLU*mul | 8% | 5% |
| idle between kernels | 8% | ~0% |

Every small kernel costs ~5 us on this VF (a 3584-element `add_` in a HIP graph: 5.2 us launch to launch):
~270 such kernels are ~45% of a Qwen-7B step. The profiler kernel durations are accurate (they match
standalone timings); it only adds ~1.5 us launch gaps.

70B per-layer GEMVs in the model vs a pure read of the same bytes (~4.9 TB/s): gate_up 84 us (2.85 TB/s),
down 38 us (3.1), qkv 20 us (2.2), o 17.5 us (1.9). Standalone the same kernels are 15-25% faster
(gate_up 67-75 us); the gap is not the TLB (same speed rotating 1 GB or 32 GB of weight copies).

### The M=1 GEMV is ALU-bound, and the fast access pattern constrains the fix
Counters, L70B gate_up M=1 (`rocprofv3 --pmc`, one counter per run): v6 runs 2.45 VALU lane-ops per
weight with VALUBusy 70%. At the ~1.45 GHz this load runs at, 100% VALU at 5 TB/s is ~2.8 ops per weight.
Overheads on top of the ~1.1 ops of unpack + dot: x pair conversion and sums per 32-value chunk, a full
64-lane reduction after every chunk (KT=256 configs: one chunk per thread), scale math per chunk.

Load-only variants of v6 (same grid and loads, no math) show the access pattern matters as much:

| L70B gate_up, load only | KT=256 | KT=128 | KT=64 (one wave per row-set, loops over K) |
|---|---|---|---|
| R=1 / 2 / 4 / 8 | 4.6 / 5.1 / 5.0 / 4.8 TB/s | 5.2 / 4.9 / 4.9 / 4.3 | 3.7 / 3.9 / 4.2 / 4.1 |

Full bandwidth needs several waves of a block splitting each row's K and issuing their loads at once.

Kernels tried (all correct, kept as experiments, not in the tuner's candidate set):
- v7 `w4a16_stream.hip`: persistent waves, ring of D units in flight. Same speed as v6 (0.85-1.05x).
  The compiler serializes the ring: a conditional refill, a global store or the loop back-edge makes
  SIInsertWaitcnts emit `s_waitcnt vmcnt(0)`, so at most one batch of D units is in flight. Moving the
  stores to LDS and making the ring branch-free removed all but the back-edge wait.
- v8 `w4a16_lds.hip`: x converted once per block into LDS (fp16 pairs + chunk sums, zero-padded, bank-
  conflict-free), persistent pipelined waves, DPP reduction. VALU down 30% (1.71 ops/weight, VALUBusy 31%),
  but still ~3.5 TB/s: it uses the one-wave-per-row pattern that caps at ~4.2 TB/s even without math.
- v9 `w4a16_mf1.hip`: dot products on MFMA at M=1 with a diagonal trick (lane l = n + 16 kq loads chunk
  4n + kq, so the 4 lanes an MFMA sums share a quantization group; D[n][n] is the group's sum; a second MFMA
  against ones gives the group's x sum). VALU only unpacks. Correct but 1.3x slower than v6 (91 us):
  each wave does one unit, and the dependent MFMA chains plus per-unit epilogue serialize.
  Found on the way: the inline-asm `v_and_or_b32` helper produced wrong nibbles for `wd >> 4` / `wd >> 12`
  operands in this kernel (plain C is correct; the GEMV/MFMA kernels' uses are unaffected and tested).
- v6 with the DPP wave reduction instead of 6 `ds_bpermute` steps: 0.97-1.06x (noise). Kept.
Run-to-run noise on this VF is ~10% for the same kernel at different times, so wins below that need
interleaved A/B runs (`hip/ab_gemv.py`: old and new .so alternated, best of 4 rounds).

### Fusion
- **Fused gate_up GEMV + SiLU-and-mul** (`w4a16_gemv_silu`, plugin op `w4a16::linear_silu`, MLP patch for
  LlamaMLP / Qwen2MLP; `W4A16_FUSE_SILU=0` disables). A row-set takes R/2 gate rows and the matching up rows
  and writes silu(g) * u: no extra work per weight, half the output writes, one kernel less per layer.
  Microbench (gate_up + vLLM `silu_and_mul` vs fused): Qwen-7B M=1 33.8 -> 22.9 us, Llama-8B 27.8 -> 20.4,
  L70B 91.8 -> 78.2 (M=2: 114 -> 92); no gain at M=4 (MFMA path), so the plugin times both per M <= 4 at
  load and keeps the faster. In the model: Qwen-7B batch-1 decode 3.16 -> 3.02 ms/step.
- vLLM's rope + KV-cache fusion (`fuse_rope_kvcache`, needs `use_inductor_graph_partition`) runs AITER's
  `fused_qk_rope_reshape_and_cache`, which requires a bf16/fp8 KV cache: unusable with `--dtype float16`
  (the comparison's setting). Attention backends: TRITON_ATTN same speed as ROCM_ATTN; ROCM_AITER_FA fails
  to JIT-build `paged_attention_v1` in this venv.
- Fusing add+RMSNorm or SiLU into the *consumer* GEMV's prologue would recompute them once per row-set
  (thousands of times per value) in an ALU-bound kernel; epilogue fusions (like SiLU above) are free.

Serving with plugin v4 (fused gate_up+SiLU, DPP-reduce GEMV) + AITER (`serve_results/v2_*`), output tok/s at
c = 1 / 4 / 16 / 64, against the section 12 hybrid:
- Qwen2.5-7B AWQ: 291 / 839 / 2249 / 4471 (was 279-280 / 864-871 / 2314-2317 / 4476-4535): +4% at c=1, rest within noise.
- Llama-3.1-70B AWQ: 56 / 146 / 338 / 546 (was 56 / 150 / 345 / 553): no change.

### The GPU is power-capped under decode
`rocm-smi` sampled every 2 s during the 70B serving run: package power sits at the 750 W cap and sclk drops
from 2.1 GHz to 1.1-1.6 GHz under load (idle samples: 2.1 GHz at 170-215 W). An ALU-bound GEMV slows with the
clock, which explains most of the 15-25% gap between in-model and standalone kernel times. Lever: fewer
VALU ops per weight (less power and fewer cycles), e.g. a Marlin-style pre-shuffled layout that feeds MFMA
directly from loads.

## 14. Mid-M GEMM, MI300X profile vs H100 SXM, plugin v5 (2026-12-07)

H100 SXM numbers: branch `h100-compare` (docs/H100_COMPARISON.md sections 4-5).

### Where MI300X loses (Qwen2.5-7B / Llama-3.1-8B AWQ)
Pure decode step, ms (`vllm/profile_decode.py`, 1024-token prompts), before this section's kernel:

| | b16 MI300X | b16 H100 | b64 MI300X | b64 H100 |
|---|---|---|---|---|
| Qwen-7B | 5.13 | 5.07 | 7.86 | 6.94 |
| Llama-8B | 5.60 | 5.26 | 12.02 | 9.03 |

Per kernel at batch 64 (eager trace, `cudagraph_mode NONE`): int4 GEMMs 5.1 ms (Qwen) / 7.3 ms (Llama) vs
H100 3.70 / 4.19; attention 1.4 / 2.8 ms vs H100 1.87 / 3.74 (MI300X ahead). So batch-64 decode lost on the
M = 64 weight GEMMs only; at batch 16 decode was level, and the serving gap at concurrency 16 comes mostly
from mixed (prefill) steps: hipBLASLt fp16 runs 550-650 TFLOPS on these shapes at M = 1k-16k (H100 cuBLAS
~750); PyTorch TunableOp changes nothing (within +-8%); the dequant pass adds 10-25% at M ~1-2k, ~1% at 16k.

Profiling traps (ROCm 10 rocprofv3): kernels launched inside HIP graphs are not traced (use
`--cc '{"cudagraph_mode":"NONE"}'` for per-kernel time, wall clock from the graph run); `vllm serve` under
rocprofv3 writes no trace (engine killed by signal before flush) and leaves an orphan EngineCore holding
~163 GB: hence `vllm/profile_serve_offline.py` (offline closed-loop stand-in) and `profile_summary_rocm.py`.

### `hip/w4a16_gemm.hip`: LDS-staged MFMA GEMM for 4 < M <= 256 (config key "GM")
x staged once per block in LDS in MFMA A-operand order (+ per-chunk row sums for the zero point), waves
split N, register ring of PD chunks in flight, split-K with an in-kernel last-block reduction. What it took:
- **Weight layout.** Row-major w made each wave load 16 rows x 64 B: a load-only skeleton capped at
  ~1.9 TB/s. Weights (and meta) are re-tiled at load time (`w4a16.tile_for_gemm`: [N/16][K/128][64 lanes]
  [16 B], one 1 KB contiguous load per wave per chunk): skeleton 3.4-3.6 TB/s. Costs a second copy of the
  weights (kept only for layers where tuning picks GM).
- **`__threadfence()` on gfx942 writes back and invalidates the whole L2**: split-K got slower the more it
  split. Partials now use system-scope relaxed atomic store/load (sc0 sc1) and a system-scope counter
  (an agent-scope atomic stays in the XCD's own L2: tiles split across XCDs never saw "last").
- **Compiler bug:** `__builtin_amdgcn_raw_buffer_store_b32` of `acc[..][e]` stored element 0 for every e.
- **Conditional loads** in the ring (`if (c < c1)`) made the compiler emit `vmcnt(0)` and drain the ring:
  branch-free padding chunks with scale 0 instead.
- **One MFMA accumulator chain** at TM = TN = 1 was the largest remaining cost: two chains.
Ablations (70B gate_up, M = 16): MFMA chain -17 us, staging -5, barrier -5, meta gather ~-10.

Per layer vs the previous best path (our MFMA / AITER / dense): 70B 1.25-1.9x at M = 8-64; Qwen/Llama
gate_up and down 1.2-1.6x at M = 16-64; small qkv/o layers 0.8x at M <= 16 (tuner keeps the old path),
~1.0-1.45x at 32-64. Still only 0.7-1.2 TB/s at M = 64-128 (issue-bound; barrier per 128-k chunk).

### Plugin v5 (cache version 5: GM is a tuning candidate for 4 < M <= 256)
Decode, ms/step: Qwen b16 4.72 (H100 5.07), b64 7.67 (6.94); Llama b16 5.24 (5.26), b64 9.26 (9.03).

Serving (`serve_bench.sh`, `--max-num-batched-tokens 16384`), output tok/s, run 1 / run 2, vs H100 SXM mean:

| model | c=1 | c=4 | c=16 | c=64 |
|---|---|---|---|---|
| Qwen2.5-7B, v5 | 295 / 291 | 841 / 840 | 2372 / 2354 | 4447 / 4435 |
| Qwen2.5-7B, H100 SXM | 224 | 887 | 2715 | 5647 |
| Llama-3.1-8B, v5 | 295 / 294 | 783 / 773 | 2161 / 2142 | 3879 / 3902 |
| Llama-3.1-8B, H100 SXM | 228 | 884 | 2507 | 4575 |

vs plugin v4: c=16 +5% (Qwen) / +11% (Llama), c=64 Llama +5%. MI300X leads at c=1 (1.29-1.31x); H100 still
leads at c=4 (1.05-1.14x), c=16 (1.15-1.17x), c=64 (1.18-1.27x). Remaining gap: mixed (prefill) steps
(fp16 GEMM efficiency), M = 64 decode GEMMs, and ~270 small per-step kernels at ~5 us each.
