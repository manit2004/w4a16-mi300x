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
