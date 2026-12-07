# Comparing against H100: plan for an apples-to-apples run

There is no published H100 benchmark that matches ours: a 4-bit (AWQ/GPTQ) model in vLLM, one GPU, a
concurrency sweep on the same models (searched 2026-12-06). The only close public number is a bf16 one
(Runcrate, below). So the H100 side has to be measured with the same scripts, models and settings.

**Status (2026-12-07):** measured on an **H100 SXM** (80 GB HBM3, 700 W), the MI300X's peer by AMD's own
choice, rather than the H100 PCIe planned in section 2. Qwen2.5-7B AWQ and Llama-3.1-8B AWQ are done
(two runs each); Llama-3.1-70B is not yet run. Results and the setup are in section 4; the comparison
table is in section 3.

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

