# MI300X tuning plan: closing the gap to H100 SXM

Goal: the hybrid plugin on MI300X beats stock vLLM on H100 SXM at every concurrency (1, 4, 16, 64) for
Qwen2.5-7B AWQ and Llama-3.1-8B AWQ, by more than run-to-run noise, with the serving settings of
[H100_COMPARISON.md](H100_COMPARISON.md) unchanged. Then repeat for Llama-3.1-70B.

Background: FINDINGS.md (MI300X kernel work, sections 1-12) and H100_COMPARISON.md section 4 (H100 SXM
results). Estimates below that are not measurements are marked *(estimate)*; step 0 exists to replace them.

## Where we stand

Output tok/s; "needed" is the speedup the MI300X plugin needs to beat H100 SXM by 5%.

| model | conc | MI300X plugin | H100 SXM | needed |
|---|---|---|---|---|
| Qwen2.5-7B AWQ | 1 | 279 | 224 | ahead (1.25x) |
| | 4 | 864 | 887 | 1.08x |
| | 16 | 2314 | 2715 | 1.23x |
| | 64 | 4535 | 5647 | 1.31x |
| Llama-3.1-8B AWQ | 1 | 271 | 228 | ahead (1.19x) |
| | 4 | 789 | 884 | 1.18x |
| | 16 | 1930 | 2507 | 1.36x |
| | 64 | 3705 | 4575 | 1.29x |

The hardware allows it. W4A16 linear layers do ~4·M FLOP per weight byte, so both GPUs are bandwidth-bound
up to M ≈ 65-75 per layer, and MI300X reads 5.0 TB/s (FINDINGS section 9) against H100 SXM's 3.35 TB/s
spec: about 1.5x at equal software efficiency. For compute-bound prefill MI300X has 1307 vs 989 dense
fp16 TFLOPS (1.32x).

## Measured on H100 SXM (steps 0b and 0c done, 2026-12-07)

Details: [H100_COMPARISON.md](H100_COMPARISON.md) section 5. What changes the plan:

- **Mixed (prefill) steps are 20-40% of H100's GPU time at concurrency 16-64**, and > 90% of each is the
  4-bit GEMM at M ≈ 1000-16384. Per layer, MI300X is 1.5-1.7x slower there, and its fp16 hipBLASLt GEMMs
  run at ~41% of peak against cuBLAS's ~76%. This is likely the largest single cause of the concurrency
  16 gap, so **the large-M path (step 3 below) moves to first**, with step 1 (dequant) as its quick part.
- **Decode GEMMs at M = 4-16 are already about level with Machete** (per step 0.86-1.27x); at M = 64 H100
  is 1.3-1.4x faster. Step 2 stays, after step 3.
- **Attention is 27% (Qwen) and 41% (Llama) of an H100 decode step at concurrency 64.** Measuring
  MI300X's attention (step 0a) decides how high step 5 goes.
- **H100's stock path is not its best:** Marlin beats Machete at M ≤ 32. If vLLM starts routing small M
  to Marlin, H100 decode GEMMs get ~20-25% faster. Keep a margin at concurrency 1-16.

Revised order: **0a** (MI300X profile, same method with `rocprofv3`) → **1 + 3** (dequant rewrite, then a
fused int4 GEMM for M ≥ 256 and hipBLASLt tuning) → **5** (attention, if 0a shows MI300X behind there)
→ **2** (M = 32-256) → **4** (M = 4-16).

## What a step looks like at each concurrency *(estimate)*

| conc | linear-layer M per step | what dominates |
|---|---|---|
| 1 | 1 (decode); ~1024 on a prefill step | weight reads + fixed per-step overhead (norms, RoPE, sampling, launches) |
| 4 | 4 | weight reads |
| 16 | 16; ~1040 on steps carrying a prompt | weight reads, KV reads, mixed steps |
| 64 | 64; ~1090+ on mixed steps | prefill, KV reads, weight reads |

Two consequences of the 1024 in / 256 out workload:

1. **Prefill is about 4x the decode token count.** At concurrency 64, a new 1024-token prompt enters
   roughly every 4 decode steps, so a large share of steps are mixed batches with M in the
   1000-16384 range. Those go through the plugin's dense path: dequantize every weight to fp16 (0.5 B
   read + 2 B written per weight), then hipBLASLt reads it again. For a 7B model that is ~16 GB of
   dequant traffic plus ~13 GB of GEMM weight reads per mixed step, against ~3.3 GB for a fused int4
   kernel. The README already notes the dequant kernel is ~4x slower than it should be.
2. **KV-cache reads rival weight reads at high concurrency.** Per token of context: Qwen-7B 57 KB
   (28 layers × 4 KV heads × 128 × K,V × fp16), Llama-8B 131 KB. At concurrency 64 with ~1150 tokens of
   context per request, one decode step reads ~4.2 GB of KV for Qwen-7B (weights 5.4 GB) and ~9.7 GB
   for Llama-8B (weights 5.4 GB). That is attention, not our kernels: AITER/vLLM ROCm attention against
   vLLM's Hopper attention on H100. This may explain why Llama-8B needs more than Qwen-7B at 16 and 64.

## Fairness rules

- Serving flags, workload and vLLM version stay identical on both GPUs (H100_COMPARISON.md section 2).
- Kernel changes inside the plugin are fair game; they are the point.
- Any engine-level change (attention backend, KV-cache dtype, scheduler settings) that is not part of
  the plugin must be tried on H100 too, and the comparison reported with both sides changed.
- Using MI300X's extra memory (e.g. keeping fp16 weights for prefill, step 3c) is allowed but must be
  reported with the memory it costs, since it does not scale to 70B.
- Output must stay within the current tolerance: 1.8e-3 relative error per layer against AITER, and
  WikiText-2 perplexity within 0.25% of the bf16 reference (FINDINGS sections 6 and 12).
- Two serving runs per configuration; report both.

## Step 0: measure before changing anything (1 day)

0a. **Time breakdown of one decode step on MI300X**, concurrency 1, 16 and 64, Qwen-7B and Llama-8B,
    hybrid plugin. `rocprofv3 --kernel-trace` on `vllm serve` during `vllm bench serve` (or
    `vllm/bench_vllm.py` offline for pure decode). Bucket kernel time into: our GEMV/MFMA, AITER
    `gemm_a16w4`, dequant, hipBLASLt, attention, norms/RoPE/activation, sampling, and idle gaps. Separate
    pure-decode steps from mixed steps (vLLM step logging or the step's total M).
0b. **Done** (H100_COMPARISON.md section 5). **Same breakdown on H100 SXM** with `nsys profile`. It shows how much
    of NVIDIA's lead is GEMM (Machete) versus attention versus overhead.
0c. **Done** (`vllm/kernel_h100.json`, H100_COMPARISON.md section 5). **Per-layer Machete timings on H100** for the shapes and M values of FINDINGS section 12
    (`kernel_vs_aiter.py` layout: 11 layers × M = 1..1024). This gives a per-layer, per-M target for
    every MI300X kernel, in microseconds and as a share of each GPU's read floor.

Decision gate: rank steps 1-5 by measured time saved per concurrency. The order below is the expected
one; change it if 0a/0b say otherwise.

## Step 1: rewrite the dequant kernel (small, fast win for mixed steps)

`hip/w4a16_dequant.hip` currently: one thread per 4-byte word, a scale/zero load per word, and a
float conversion with multiply per value. Change to:

- 16-byte loads per thread (4 words, 32 values), stores as 4 × 16 bytes, non-temporal on both sides.
- Magic-number int4 → fp16 conversion with `v_and_or_b32` and a packed `v_pk_fma_f16` for
  `(q - z) * s`, as in the GEMV kernel (FINDINGS section 7).
- One metadata load per group per thread (G = 128 values = 4 threads' worth): broadcast through
  registers.

Target: dequant at ≥85% of read + write bandwidth (2.5 B per weight). Measure each Qwen/Llama shape in
`hip/` against a pure copy of the same bytes. Expected effect: TTFT and mixed-step time at
concurrency 16-64, and all of Llama-70B's prefill.

## Step 2: a real GEMM for M = 32-256 (decode at concurrency 32-64)

Today: our MFMA kernel loses to AITER at M = 32-64 (0.5-0.85x), AITER is used for M = 32-128 and is
itself weak there, and dense takes over at M ≥ 256 (FINDINGS sections 8 and 12). Machete covers this range
on H100. Design, from the causes already identified in FINDINGS section 8:

- **x staged in LDS once per block** and shared by waves that split N. Today every block re-reads and
  re-converts all of x; at M = 64 that x traffic from L2 is ~8x the weight traffic.
- **Weights pre-shuffled at load time** into the MFMA operand layout (the plugin already converts every
  layer at load time, so this costs nothing at runtime): no LDS round-trip or permutes for weights.
- **Magic-number dequant in registers** in the main loop, as in the GEMV kernel, with the zero point
  folded into a per-group correction.
- **Split-K across blocks with an in-kernel last-block reduction** so small-N layers (qkv, o) still fill
  304 CUs.
- `v_mfma_f32_32x32x8f16` for M ≥ 32 (fewer instructions per FLOP than 16x16x16 at this size).
- Tune tile sizes per (shape, M bucket) in `tune()`, as now.

Target: ≥ 1.2x AITER at every layer for M = 32-128, and at least Machete's share of read floor
(from 0c) at M = 16-64. Extend upward to M = 256 if it beats dense there.

## Step 3: large M (≥ 256): the mixed and prefill steps (first, per the H100 profile)

3a. **Fused int4 GEMM for M = 256-1024+.** Extend step 2's kernel with larger tiles. At this M the GEMM
    is compute-bound, so the in-register dequant hides behind the MFMAs, and the 2.5 B/weight dequant
    pass and the fp16 re-read disappear. Compare against step 1's dequant + hipBLASLt per layer and keep
    the faster per bucket.
3b. **Check hipBLASLt efficiency** for the fp16 GEMMs that remain (`hipblaslt-bench` on the dense path's
    shapes at M = 1024-16384). If it is well under ~70% of 1307 TFLOPS, try tuned solutions (hipBLASLt
    offline tuning) for these shapes.
3c. *(Optional, report separately)* **Keep fp16 copies of the weights for M ≥ 1024.** It removes the
    dequant entirely and uses MI300X's memory advantage (7B: +15 GB, fits easily; 70B: +140 GB, does not
    fit with the KV cache). Only report it as a separate configuration, with the memory used.

## Step 4: decode M = 4-16 (concurrency 4 and 16)

Ours is already 1.1-1.6x AITER here, but Qwen gate_up is 0.97-0.98x at M = 4-8 and concurrency 4 is
still behind H100 on Llama-8B.

- **Activations pre-converted by the producing op** (FINDINGS section 9's next lever): RMSNorm and
  SiLU·mul write x directly in the fp16 pair layout plus per-chunk sums, removing per-thread x
  conversion and its registers from the GEMV/MFMA kernels. This needs a fused norm/activation op in the
  plugin.
- **Tune at the real M**, not the bucket: M = 5-15 now runs the M = 16 config and M = 17-31 runs the
  M = 32 one. Add buckets 5-8, 12, 24, 48 or tune on demand per exact M at load time.
- **Tune under realistic cache state**: run tuning with L2/Infinity Cache flushed between reps, since in
  serving the weights are never cache-resident. Raise reps on the virtualized GPU (~5% noise).

## Step 5: attention and per-step overhead (outside the GEMMs)

Size this from 0a/0b first; it may matter as much as steps 2-3 at concurrency 16-64.

- **Attention backend**: try every ROCm decode attention backend vLLM 0.34 offers on MI300X (AITER
  flash/paged attention, Triton unified attention) at concurrency 16 and 64, and take the best. This is
  an engine-level setting: also note which backend H100 used (it is in the server log).
- **Per-step overhead at concurrency 1**: neither GPU reaches its read floor at concurrency 1 (H100 SXM
  ~40% of spec; MI300X plugin ~33% of 5.0 TB/s). From 0a, find kernels between the GEMMs that cost
  more than their bytes (norms, RoPE, residual adds, sampling, lm_head) and fuse or replace them, e.g.
  AITER fused RMSNorm + add, and confirm the whole decode step is one HIP graph (no gaps between kernels
  in the trace).
- **KV-cache fp8** halves KV traffic at concurrency 64, but it changes outputs and is an engine setting:
  only as a both-GPUs experiment, never in the main comparison.

## Step 6: re-measure and extend

1. After each step: per-layer results (`kernel_vs_aiter.py`, plus Machete numbers from 0c), then serving
   at concurrency 1/4/16/64 for Qwen-7B and Llama-8B, two runs each, plus a perplexity check.
2. When 7B/8B are ahead everywhere: Llama-3.1-70B on both GPUs. On H100 SXM with 80 GB, 70B leaves ~25 GB
   for KV cache against ~27 GB needed for 64 × 1280 tokens *(estimate)*, so expect queueing there; report
   it as the hardware limit it is.
3. Then H200 (4.8 TB/s, 141 GB), MI300X's closest match on paper.

## Milestones

| milestone | done when |
|---|---|
| M0 | 0a-0c measured (0b, 0c done on H100 SXM); steps re-ranked by measured time per concurrency |
| M1 | dequant kernel at ≥85% of read+write bandwidth; serving re-run |
| M2 | fused int4 GEMM for M ≥ 256 (or dense path + hipBLASLt tuned) at least level with Machete per layer at M = 256-1024; concurrency 16 ahead of H100 SXM on both models |
| M3 | M = 32-128 kernel ≥ 1.2x AITER on all 11 layers, and attention level with H100's share; concurrency 64 ahead of H100 SXM on both models |
| M4 | concurrency 4 ahead on Llama-8B; all points ahead by > 5% in both runs; perplexity unchanged |
| M5 | Llama-70B on both GPUs; then H200 |
