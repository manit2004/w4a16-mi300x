# Comparing against H100: plan for an apples-to-apples run

There is no published H100 benchmark that matches ours: a 4-bit (AWQ/GPTQ) model in vLLM, one GPU, a
concurrency sweep on the same models (searched 2026-12-06). The only close public number is a bf16 one
(Runcrate, below). So the H100 side has to be measured with the same scripts, models and settings.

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

Output tok/s; fill in the H100 column:

| model | conc | MI300X stock (Triton) | MI300X stock + AITER | MI300X hybrid plugin | H100 PCIe stock |
|---|---|---|---|---|---|
| Qwen2.5-7B AWQ | 1 | 86 | 197 | 279 | |
| | 4 | 340 | 741 | 864 | |
| | 16 | 1207 | 2109 | 2314 | |
| | 64 | 2510 | 3959 | 4535 | |
| Llama-3.1-8B AWQ | 1 | | 183 | 271 | |
| | 4 | | 681 | 789 | |
| | 16 | | 1778 | 1930 | |
| | 64 | | 3245 | 3705 | |
| Llama-3.1-70B AWQ | 1 | | 28 | 56 | |
| | 4 | | 111 | 150 | |
| | 16 | | 257 | 345 | |
| | 64 | | 415 | 553 | |

Stock (Triton) numbers for Llama are in FINDINGS.md section 11.

Present it as two comparisons:

1. **Hardware:** MI300X stock + AITER vs H100 stock. This is what each vendor ships today.
2. **Best available:** MI300X hybrid plugin vs H100 stock. This shows what our kernels add.

For a comparison with the MI300X's real peer, repeat the same plan on an H100 SXM or H200.
