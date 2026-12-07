# Comparing against H100: plan for an apples-to-apples run

There is no published H100 benchmark that matches ours: a 4-bit (AWQ/GPTQ) model in vLLM, one GPU, a
concurrency sweep on the same models (searched 2026-12-06). The only close public number is a bf16 one
(Runcrate, below). So the H100 side has to be measured with the same scripts, models and settings.

**Status (2026-12-07):** measured on an **H100 SXM** (80 GB HBM3, 700 W), the MI300X's peer by AMD's own
choice, rather than the H100 PCIe planned in section 2. Qwen2.5-7B AWQ and Llama-3.1-8B AWQ are done
(two runs each); Llama-3.1-70B is not yet run. Results and the setup are in section 4; the comparison
table is in section 3; per-layer kernel timings and a per-step profile on H100 are in section 5.

## 1. Which NVIDIA GPU is the MI300X's equivalent?

Vendor spec-sheet values, dense (no sparsity):

| | MI300X | H100 PCIe | H100 SXM | H100 NVL | H200 SXM |
|---|---|---|---|---|---|
| Memory | 192 GB HBM3 | 80 GB HBM2e | 80 GB HBM3 | 94 GB HBM3 | 141 GB HBM3e |
| Memory bandwidth | 5.3 TB/s | 2.0 TB/s | 3.35 TB/s | 3.9 TB/s | 4.8 TB/s |
| FP16/BF16 dense | 1307 TFLOPS | 756 TFLOPS | 989 TFLOPS | 835 TFLOPS | 989 TFLOPS |
| Power | 750 W | 350 W | 700 W | 350-400 W | 700 W |
| Form factor | OAM module | PCIe card | SXM module | PCIe card | SXM module |

- **AMD's own comparison target was the H100 SXM**: same generation, same 700-750 W module class.
- **By specs, the H200 is the closest match**: similar memory size and bandwidth, the same compute as
  the H100 SXM.
- **The H100 PCIe is a lower class**: about 40% of the MI300X's bandwidth, under half its power and
  memory. A comparison against it is valid as "a common cloud GPU", but cost per million tokens is the
  fair metric there, not raw speed. Say this wherever the numbers are shown.

Why bandwidth matters most here: at small batch sizes every generated token reads all the weights once,
so memory bandwidth sets a hard speed limit. For Llama-3.1-70B AWQ (~37 GB of weights) that limit is
about 55 tok/s on H100 PCIe, ~90 on H100 SXM, ~130 on H200 and ~140 on MI300X (we measure ~3.9 TB/s of
the MI300X's 5.3 TB/s spec in a pure read test, so ~105 in practice). Our MI300X result is 56 tok/s.

## 2. What to run on the H100 PCIe

Goal: change only the GPU. Everything else matches the MI300X runs in FINDINGS.md sections 11-12.

### Keep identical

| | value | notes |
|---|---|---|
| vLLM | **0.34.0** | Same version as the MI300X runs. If no 0.34.0 CUDA build exists, use the nearest one and record it. |
| Models | exact repos and revisions below | Download with `--revision`. |
| Serve flags | `--dtype float16 --max-model-len 4096 --gpu-memory-utilization 0.85` | All set by `vllm/serve_bench.sh`. |
| Batch token limit | `--max-num-batched-tokens 16384` | vLLM picked 16384 on MI300X; the CUDA default can differ, so pass it explicitly. |
| Prefix caching, chunked prefill, torch.compile, CUDA graphs | vLLM defaults | Do not add `--enforce-eager`. |
| Workload | random, 1024 in / 256 out, `--ignore-eos`, concurrency 1/4/16/64, prompts max(8×C, 32), warm-ups = C, seed 0 | All set by `vllm/serve_bench.sh`. |
| 4-bit kernel | whatever vLLM picks (AWQ → Marlin on Hopper) | Record which kernel the server log names. |

Models (`hf download REPO --revision REV --local-dir models/NAME`):

| name | repo | revision |
|---|---|---|
| Qwen2.5-7B-Instruct-AWQ | Qwen/Qwen2.5-7B-Instruct-AWQ | b25037543e9394b818fdfca67ab2a00ecc7dd641 |
| Llama-3.1-8B-Instruct-AWQ | hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 | db1f81ad4b8c7e39777509fac66c652eb0a52f91 |
| Llama-3.1-70B-Instruct-AWQ | hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4 | 2123003760781134cfc31124aa6560a45b491fdf |
| Qwen2.5-7B-Instruct-GPTQ-Int4 (optional) | Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 | e9c932ac1893a49ae0fc497ad6e1e86e2e39af20 |

All are 4-bit, group size 128, with zero points.

### Commands

```bash
git clone https://github.com/manit2004/w4a16-mi300x && cd w4a16-mi300x/vllm
pip install vllm==0.34.0
for M in Qwen2.5-7B-Instruct-AWQ Llama-3.1-8B-Instruct-AWQ Llama-3.1-70B-Instruct-AWQ; do
  VLLM_RUN=python BENCH_EXTRA=--save-detailed ./serve_bench.sh ../models/$M h100pcie_${M,,} 0 "1 4 16 64" \
    --max-num-batched-tokens 16384
done
python -m vllm.collect_env > serve_results/h100pcie_env.txt
nvidia-smi -q > serve_results/h100pcie_nvidia_smi.txt
```

`VLLM_RUN=python` replaces the ROCm wrapper; the plugin is not installed on H100, so these are stock
vLLM runs (`PLUGIN=0`).

### Check the rented machine first

Run the published bf16 benchmark on the same card before anything else (krrish-t's
`vllm/h100_compare.sh bf16` on the `h100-compare` branch; Qwen2.5-7B-Instruct bf16, 512 in / 256 out,
concurrency 1/8/32/64, seed 42). The published H100 PCIe numbers are
104 / 776 / 2566 / 4515 tok/s
([Runcrate, HF forum, 2026-10-26](https://discuss.huggingface.co/t/vllm-on-three-gpus-qwen2-5-7b-tokens-per-second-and-cost-per-1m-tokens-on-rtx-a6000-l40s-and-h100/191025),
vLLM 0.11.0). If ours are not within about 10% of those, something about the machine differs (clocks,
power cap, a shared GPU), and its AWQ numbers should not be used.

### Record

- GPU variant (PCIe, SXM or NVL), driver and CUDA version, power limit and clocks
  (`nvidia-smi -q`).
- `vllm.collect_env` output.
- The 4-bit kernel vLLM chose, from the server log.
- The server log's "Maximum concurrency" line. 70B on 80 GB leaves ~25 GB for KV cache, which may not
  hold 64 × 1280 tokens. If vLLM queues or preempts requests at concurrency 64, that is a real hardware
  limit: report it, don't tune it away.
- The hourly price paid, for cost per million output tokens:
  `$/h ÷ (output tok/s × 3600) × 10^6`.

### Repeats

Throughput varied by up to ~15% between identical MI300X runs (70B at concurrency 64: 415 vs 348 tok/s
stock). Run each configuration twice on both GPUs and report both runs, or their mean.

## 3. What to compare against (MI300X, from FINDINGS.md section 12)

Output tok/s. H100 SXM is the mean of two runs (section 4); the H100 PCIe column is not measured.

| model | conc | MI300X stock (Triton) | MI300X stock + AITER | MI300X hybrid plugin | H100 SXM stock | H100 PCIe stock |
|---|---|---|---|---|---|---|
| Qwen2.5-7B AWQ | 1 | 86 | 197 | 279 | 224 | |
| | 4 | 340 | 741 | 864 | 887 | |
| | 16 | 1207 | 2109 | 2314 | 2715 | |
| | 64 | 2510 | 3959 | 4535 | 5647 | |
| Llama-3.1-8B AWQ | 1 | | 183 | 271 | 228 | |
| | 4 | | 681 | 789 | 884 | |
| | 16 | | 1778 | 1930 | 2507 | |
| | 64 | | 3245 | 3705 | 4575 | |
| Llama-3.1-70B AWQ | 1 | | 28 | 56 | not run | |
| | 4 | | 111 | 150 | not run | |
| | 16 | | 257 | 345 | not run | |
| | 64 | | 415 | 553 | not run | |

Stock (Triton) numbers for Llama are in FINDINGS.md section 11.

The two comparisons, as H100 SXM ÷ MI300X (above 1 means H100 is faster):

| model | conc | 1. Hardware: H100 stock ÷ MI300X stock + AITER | 2. Best available: H100 stock ÷ MI300X plugin |
|---|---|---|---|
| Qwen2.5-7B AWQ | 1 | 1.14x | 0.80x |
| | 4 | 1.20x | 1.03x |
| | 16 | 1.29x | 1.17x |
| | 64 | 1.43x | 1.25x |
| Llama-3.1-8B AWQ | 1 | 1.25x | 0.84x |
| | 4 | 1.30x | 1.12x |
| | 16 | 1.41x | 1.30x |
| | 64 | 1.41x | 1.23x |

Present it as two comparisons:

1. **Hardware:** MI300X stock + AITER vs H100 stock. This is what each vendor ships today.
2. **Best available:** MI300X hybrid plugin vs H100 stock. This shows what our kernels add.

For a comparison with the MI300X's real peer, the plan was run on an H100 SXM (section 4); an H200 run is still open.

## 4. H100 SXM results (2026-12-07)

### Machine and software

| | value |
|---|---|
| GPU | NVIDIA H100 80GB HBM3 (SXM), Hopper, 1 GPU, 700 W power limit (default and max), max clocks SM 1980 MHz / memory 2619 MHz |
| Driver / CUDA | 595.91.07, CUDA runtime 13.2 |
| vLLM | 0.34.0 (official CUDA wheel, same version as the MI300X runs) |
| PyTorch | 2.14.0+cu130 |
| 4-bit kernel | **Machete** (`Using MacheteLinearKernel for AutoAWQMarlinLinearMethod`), not Marlin as section 2 expected. Machete is vLLM's Hopper-specific mixed-precision GEMM. |
| Host | 128 CPU cores, 503 GB RAM (Vast.ai instance) |

Full records: `vllm/serve_results/h100sxm_env.txt` (`vllm.collect_env`) and
`vllm/serve_results/h100sxm_nvidia_smi.txt` (`nvidia-smi -q`).

### Settings

As in section 2, except where listed under "Deviations". Serve: `--dtype float16 --max-model-len 4096
--gpu-memory-utilization 0.85 --max-num-batched-tokens 16384 --no-enable-extensible-kv-cache`, vLLM
defaults otherwise (prefix caching, chunked prefill, torch.compile, CUDA graphs all on). Bench: random
1024 in / 256 out, `--ignore-eos`, concurrency 1/4/16/64 with 32/32/128/512 prompts, warm-ups = C,
seed 0, `--save-detailed`. Models at the pinned revisions of section 2. Commands:

```bash
cd vllm   # VLLM_RUN defaults to /workspace/vllm_env/run.sh, a python launcher for the vLLM venv
for R in r1 r2; do
  for pair in qwen7b_awq:Qwen2.5-7B-Instruct-AWQ llama8b_awq:Llama-3.1-8B-Instruct-AWQ; do
    BENCH_EXTRA=--save-detailed ./serve_bench.sh /workspace/models/${pair#*:} h100sxm_${pair%%:*}_$R 0 "1 4 16 64" \
      --max-num-batched-tokens 16384
  done
done
```

### Machine check (bf16, published Runcrate setup)

Qwen2.5-7B-Instruct bf16, 512 in / 256 out, concurrency 1/8/32/64 with 16/64/192/320 prompts, seed 42,
no warm-ups, `--gpu-memory-utilization 0.90`, no `--max-num-batched-tokens` (as published). One run,
tag `h100sxm_bf16`.

| conc | H100 PCIe published (vLLM 0.11.0) | H100 SXM measured (vLLM 0.34.0) | ratio | TTFT p50 | TPOT p50 |
|---|---|---|---|---|---|
| 1 | 104 | 162 | 1.56x | 29 ms | 6.10 ms |
| 8 | 776 | 1202 | 1.55x | 75 ms | 6.32 ms |
| 32 | 2566 | 4181 | 1.63x | 139 ms | 6.68 ms |
| 64 | 4515 | 7225 | 1.60x | 159 ms | 7.63 ms |

There is no published SXM reference, so the check is against the PCIe numbers scaled by bandwidth
(3.35 / 2.0 TB/s = 1.68x). The ratio is steady at 1.55-1.63x, just under that, as expected for a
bandwidth-bound decode on a different vLLM version: no sign of throttling, a power cap or a shared GPU.

### AWQ results, both runs

Output tok/s, TTFT p50, TPOT p50 and ITL p99 per run (run 1 / run 2):

| model | conc | out tok/s | mean | TTFT p50 (ms) | TPOT p50 (ms) | ITL p99 (ms) |
|---|---|---|---|---|---|---|
| Qwen2.5-7B AWQ | 1 | 224 / 225 | 224 | 42 / 42 | 4.31 / 4.31 | 5.0 / 5.3 |
| | 4 | 875 / 899 | 887 | 35 / 34 | 4.45 / 4.33 | 5.5 / 5.2 |
| | 16 | 2693 / 2737 | 2715 | 180 / 167 | 4.94 / 4.91 | 6.5 / 7.9 |
| | 64 | 5645 / 5649 | 5647 | 171 / 497 | 11.35 / 8.73 | 97.8 / 47.8 |
| Llama-3.1-8B AWQ | 1 | 227 / 228 | 228 | 43 / 44 | 4.24 / 4.23 | 5.2 / 5.8 |
| | 4 | 881 / 887 | 884 | 31 / 31 | 4.43 / 4.40 | 5.3 / 6.2 |
| | 16 | 2507 / 2507 | 2507 | 269 / 307 | 5.38 / 5.16 | 7.0 / 7.8 |
| | 64 | 4577 / 4573 | 4575 | 418 / 304 | 12.17 / 12.67 | 170.7 / 111.0 |

- All requests completed at every level; no queueing beyond the concurrency limit. KV cache: 1,089,728
  tokens for Qwen-7B (266x at 4096 tokens), 478,656 for Llama-8B (117x).
- Throughput repeats within 3% (largest gap: Qwen-7B conc 4, 875 vs 899). MI300X runs varied up to ~15%.
  At conc 64 the latency split (TTFT vs TPOT, ITL p99) moves between runs while throughput does not: it
  depends on how prefills of the 1024-token prompts interleave with decode steps.

### What it shows

1. **Hardware (each vendor's stock stack):** H100 SXM is faster than MI300X + AITER at every point,
   1.14-1.43x, and the lead grows with concurrency.
2. **Best available:** the MI300X hybrid plugin beats H100 SXM at concurrency 1 (Qwen-7B 279 vs 224,
   1.25x; Llama-8B 271 vs 228, 1.19x). From concurrency 4 up H100 SXM leads: about even at 4 (1.03x on
   Qwen-7B, 1.12x on Llama-8B), 1.17-1.30x at 16 and 64.
3. **Neither side is near its bandwidth limit at concurrency 1.** H100 SXM decodes Qwen-7B at a TPOT of
   4.31 ms with 5.37 GiB of weights, about 1.3 TB/s or ~40% of its 3.35 TB/s spec. The MI300X has 1.6x
   the spec bandwidth but the plugin is only ~1.2x faster, so small-batch decode on both GPUs is limited
   by more than weight reads (attention, launch and sampling overhead per step).
4. **Where the MI300X loses is concurrency 16 and 64.** Two likely causes, not yet profiled: decode
   layers at M = 16-64, the range the plugin hands to AITER's `gemm_a16w4`, where Machete is stronger;
   and mixed prefill + decode steps (M ≈ 1000+, frequent with 1024-token prompts), where the plugin
   dequantizes every weight to fp16 before hipBLASLt. KV-cache reads also approach the weight reads at
   concurrency 64, so attention matters there too.
   The plan for closing the gap is in [MI300X_TUNING_PLAN.md](MI300X_TUNING_PLAN.md).

### Deviations from section 2

- **GPU:** H100 SXM instead of H100 PCIe. Result files are tagged `h100sxm_*`, not `h100pcie_*`.
- **4-bit kernel:** Machete, not Marlin.
- **Scripts:** `vllm/serve_bench.sh` is the version from commit 8a78bde (adds `DTYPE`, `GPU_UTIL`,
  `SEED`, `WARMUPS`, `NUM_PROMPTS`, needed for the bf16 check) with `BENCH_EXTRA` added back from `main`.
  Defaults are unchanged, so the AWQ runs use the section 11-12 settings. `vllm/h100_compare.sh` and
  `vllm/h100_compare.py` are restored from 8a78bde; the bf16 check was run through `serve_bench.sh`
  directly with the same environment as `h100_compare.sh bf16`, so the results carry the `h100sxm_bf16`
  tag. `h100_compare.py` still reads the MI300X `h100cmp_*` tags.
- **`--no-enable-extensible-kv-cache`** stays on (it is in `serve_bench.sh`), to match the MI300X runs;
  on CUDA it is not needed.

### Not done yet

- **Llama-3.1-70B AWQ:** not run. The instance had 32 GB of disk and the weights are ~37 GB. The model
  fits in 80 GB of GPU memory (~25 GB left for KV cache); it needs a machine with more disk.
- **Qwen2.5-7B GPTQ** (optional in section 2): not run.
- **Cost per million output tokens:** needs the hourly price paid for this instance.
- **H100 PCIe and H200:** not measured.


## 5. H100 SXM per layer and per step (2026-12-07)

Steps 0b and 0c of [MI300X_TUNING_PLAN.md](MI300X_TUNING_PLAN.md).

### Per layer: Machete and Marlin vs the MI300X hybrid (`vllm/kernel_h100.py`, `vllm/kernel_h100.json`)

The NVIDIA counterpart of `kernel_vs_aiter.py`: same 11 layer shapes and M values, uint4 with zero points,
group 128, fp16 activations, CUDA-graph timing over ≥ 1 GB of weight copies (H100 L2 is 50 MB). Outputs
match an fp32 reference within 4e-4 (Machete) and 3e-4 (Marlin). Measured H100 read rate: 3.13 TB/s
(fp16 sum over 4 GiB, 93% of spec). MI300X numbers are from `kernel_vs_aiter.json` on `main`; "MI300X
hybrid" is the faster of our kernels and AITER per (layer, M), which is what the plugin's tuner picks.

Time in all quantized linear layers of one forward step (per-layer times × layer count), ms:

| model | M | MI300X hybrid | H100 Machete | H100 best of Machete/Marlin | Machete ÷ MI300X | best ÷ MI300X |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | 1 | 1.41 | 3.02 | 2.25 | 2.14 | 1.59 |
| | 4 | 2.32 | 2.95 | 2.17 | 1.27 | 0.93 |
| | 16 | 2.71 | 2.96 | 2.28 | 1.09 | 0.84 |
| | 64 | 4.56 | 3.56 | 3.34 | 0.78 | 0.73 |
| | 256 | 10.75 | 6.08 | 6.08 | 0.57 | 0.57 |
| | 1024 | 30.98 | 18.45 | 18.45 | 0.60 | 0.60 |
| Llama-3.1-8B | 1 | 1.37 | 2.44 | 2.06 | 1.79 | 1.51 |
| | 4 | 2.42 | 2.38 | 1.98 | 0.98 | 0.82 |
| | 16 | 2.79 | 2.39 | 2.08 | 0.86 | 0.75 |
| | 64 | 4.84 | 3.41 | 3.07 | 0.70 | 0.63 |
| | 256 | 12.46 | 5.67 | 5.67 | 0.46 | 0.46 |
| | 1024 | 28.80 | 18.80 | 18.80 | 0.65 | 0.65 |
| Llama-3.1-70B | 1 | 11.56 | 20.68 | 15.69 | 1.79 | 1.36 |
| | 4 | 20.21 | 19.42 | 14.92 | 0.96 | 0.74 |
| | 16 | 23.71 | 19.45 | 15.73 | 0.82 | 0.66 |
| | 64 | 50.79 | 24.13 | 24.10 | 0.48 | 0.47 |
| | 256 | 137.61 | 50.35 | 50.35 | 0.37 | 0.37 |
| | 1024 | 307.00 | 192.94 | 192.94 | 0.63 | 0.63 |

Ratios above 1: MI300X faster. Per-layer ratios (Machete ÷ MI300X hybrid):

| layer | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 1024 |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen7b qkv | 3.00 | 2.33 | 1.80 | 1.73 | 1.59 | 1.28 | 1.35 | 0.75 | 0.63 | 0.53 |
| qwen7b o | 3.39 | 2.38 | 1.76 | 1.75 | 1.60 | 1.40 | 1.00 | 0.80 | 0.61 | 0.54 |
| qwen7b gate_up | 1.91 | 1.43 | 1.12 | 1.10 | 1.11 | 0.85 | 0.66 | 0.51 | 0.61 | 0.62 |
| qwen7b down | 1.90 | 1.47 | 1.19 | 1.08 | 0.81 | 0.76 | 0.69 | 0.51 | 0.48 | 0.59 |
| llama8b qkv | 2.33 | 1.47 | 1.18 | 1.11 | 1.01 | 0.79 | 1.13 | 0.59 | 0.45 | 0.60 |
| llama8b gate_up | 1.47 | 1.14 | 0.81 | 0.83 | 0.80 | 0.62 | 0.56 | 0.48 | 0.43 | 0.68 |
| llama8b down | 2.01 | 1.51 | 1.15 | 1.03 | 0.85 | 0.79 | 0.68 | 0.49 | 0.50 | 0.63 |
| llama70b qkv | 1.83 | 1.63 | 0.89 | 0.84 | 0.79 | 0.59 | 0.49 | 0.45 | 0.48 | 0.62 |
| llama70b o | 2.14 | 1.51 | 1.18 | 1.07 | 0.93 | 0.64 | 0.51 | 0.39 | 0.39 | 0.60 |
| llama70b gate_up | 1.60 | 1.12 | 0.94 | 0.87 | 0.80 | 0.58 | 0.43 | 0.31 | 0.37 | 0.67 |
| llama70b down | 2.02 | 1.25 | 0.96 | 0.96 | 0.83 | 0.53 | 0.55 | 0.39 | 0.32 | 0.56 |

Findings:
1. **M = 1-2: MI300X wins every layer**, 1.1-3.4x over Machete. Small layers are latency-bound on H100:
   Qwen qkv/o take 14.5 µs with Machete for 2-3 µs of reads (15-19% of its read floor).
2. **M = 4-16: about even with Machete** (7B/8B per step: 0.86-1.27x), behind Marlin (0.75-0.93x).
3. **M ≥ 64: H100 wins**, 1.3-2.7x per step. Worst at M = 128-256 (0.31-0.63 per layer).
4. **Marlin is faster than Machete at M ≤ 32 on every layer** (up to 1.6x on small layers), but vLLM 0.34
   picks Machete for AWQ on Hopper. H100's stock decode GEMMs are not its best: a vLLM change that
   routes small M to Marlin would make H100 ~20-25% faster on decode GEMMs.
5. **Even plain fp16 GEMMs are slower on MI300X at large M:** at M = 1024, hipBLASLt on MI300X takes
   1.4-1.7x as long as cuBLAS on H100 (`fp16_us` in both JSON files), despite 1.32x the spec FLOPS.
   Qwen gate_up at M = 1024: 530 TFLOPS on MI300X (~41% of 1307) vs 747 on H100 (~76% of 989).

### Per step under serving load (`vllm/profile_h100.sh`, `vllm/profile_summary.py`)

`nsys` on `vllm serve` (same flags as section 4) with `--profiler-config '{"profiler": "cuda"}'`;
`vllm bench serve --profile` captures each concurrency level after its warm-ups (2 × C prompts, min 8,
1024 in / 256 out). Kernels inside CUDA graphs are traced per node. Steps are split at the once-per-step
`_compute_slot_mappings_kernel`; steps longer than 1.5x the median are "mixed" (they carry prompt tokens),
the rest pure decode. Profiling slows decode steps by ~3-6% (Qwen c=1 step 4.59 ms vs TPOT 4.31 ms
unprofiled). Summaries: `vllm/profiles/h100sxm_*_summary.json`; traces are not committed (re-run the
script).

Kernels: Machete (CUTLASS) for all quantized layers, at every M; FlashAttention 3 (`FlashAttnFwdSm90` +
`FlashAttnFwdCombine`) and `reshape_and_cache_flash` for attention; cuBLAS (`nvjet`) for the fp16 lm_head;
torch.compile-fused Triton kernels for norms, SiLU·mul and RoPE.

Pure-decode steps, ms per step (share):

| model | conc | step | w4a16 GEMM | attention | idle GPU | lm_head | norm/act/rope | sampling + other |
|---|---|---|---|---|---|---|---|---|
| Qwen-7B | 1 | 4.59 | 2.82 (61%) | 0.44 (10%) | 0.71 (15%) | 0.36 (8%) | 0.12 (3%) | 0.16 (4%) |
| | 16 | 5.07 | 2.85 (56%) | 0.80 (16%) | 0.73 (14%) | 0.37 (7%) | 0.13 (3%) | 0.20 (4%) |
| | 64 | 6.94 | 3.70 (53%) | 1.87 (27%) | 0.53 (8%) | 0.38 (5%) | 0.14 (2%) | 0.35 (5%) |
| Llama-8B | 1 | 4.45 | 2.84 (64%) | 0.52 (12%) | 0.59 (13%) | 0.36 (8%) | 0.09 (2%) | 0.09 (2%) |
| | 16 | 5.26 | 2.86 (54%) | 1.30 (25%) | 0.56 (11%) | 0.36 (7%) | 0.10 (2%) | 0.12 (2%) |
| | 64 | 9.03 | 4.19 (46%) | 3.74 (41%) | 0.44 (5%) | 0.38 (4%) | 0.11 (1%) | 0.20 (2%) |

Mixed steps (decode + prompt tokens):

| model | conc | share of GPU time | mean step | w4a16 GEMM share |
|---|---|---|---|---|
| Qwen-7B | 1 | 4% | 21.7 ms | 47% (46% idle) |
| | 16 | 19% | 55.9 ms | 90% |
| | 64 | 40% | 139.6 ms | 93% |
| Llama-8B | 1 | 3% | 21.6 ms | 54% (39% idle) |
| | 16 | 20% | 93.4 ms | 91% |
| | 64 | 37% | 167.3 ms | 92% |

Findings:
1. **At concurrency 16-64, 20-40% of H100's time is mixed steps, and > 90% of that is the 4-bit GEMM at
   M ≈ 1000-16384** (Machete is used for prefill too). That is the range where MI300X is 1.5-1.7x slower
   per layer (dequant + hipBLASLt, and hipBLASLt itself at ~41% of peak). *(Estimate)* At concurrency 16,
   MI300X's decode GEMMs are about level with H100's (Qwen 1.09x faster, Llama 0.86x), so mixed steps
   alone, at ~1.6x slower on ~20% of the time, account for most of the 1.17-1.30x serving gap.
2. **Attention grows to 27% (Qwen) and 41% (Llama) of an H100 decode step at concurrency 64**, as the KV
   cache estimate predicted (Llama reads 2.3x Qwen's KV per token). MI300X's attention time is not
   measured yet; it needs the same profile with `rocprofv3`.
3. **Decode GEMMs are 46-64% of an H100 decode step**; at M = 64 (concurrency 64) H100 is 1.3-1.4x faster
   per step there.
4. **H100 idles 0.4-0.7 ms per decode step** (5-15%), even with CUDA graphs: host-side scheduling between
   steps. The MI300X side should be compared on this too.
