"""Compare h100_compare.sh results on MI300X with the published H100 PCIe run.

Reference numbers: Runcrate, "vLLM on three GPUs: Qwen2.5-7B tokens per second and cost per
1M tokens on RTX A6000, L40S and H100" (Hugging Face forum, 2026-10-26). H100 PCIe 80GB at
$3.55/h, vLLM 0.11.0, Qwen2.5-7B-Instruct bf16, random 512 in / 256 out.

Cost per 1M output tokens = $/h / (output tok/s * 3600) * 1e6. MI300X prices default to the
cheapest and median on-demand rates on inferencehub.org (2026-12-06); override with
MI300X_PRICES="1.85 3.45".
"""
import json
import os
from pathlib import Path

H100_PRICE = 3.55
# concurrency: (output tok/s, per-user tok/s, median TTFT ms)
H100_PCIE = {1: (104, 105, 25), 8: (776, 100, 62), 32: (2566, 87, 233), 64: (4515, 79, 101)}
RUNS = [("h100cmp_bf16_p0", "MI300X stock bf16"),
        ("h100cmp_awq_p0", "MI300X stock AWQ"),
        ("h100cmp_awq_p1", "MI300X plugin AWQ")]
RESULTS = Path(__file__).resolve().parent / "serve_results"


def cost(price, tok_s):
    return price / (tok_s * 3600) * 1e6


def main():
    prices = [float(p) for p in os.environ.get("MI300X_PRICES", "1.85 3.45").split()]
    cost_hdr = "".join(f"  $/1M@{p:<5.2f}" for p in prices)
    print(f"{'setup':<20}{'conc':>5}{'out tok/s':>11}{'user tok/s':>12}{'TTFT p50':>10}"
          f"{'vs H100':>9}{cost_hdr}")
    for c, (tok, user, ttft) in H100_PCIE.items():
        h100_cost = f"  ${cost(H100_PRICE, tok):.2f} at ${H100_PRICE}/h"
        print(f"{'H100 PCIe bf16 (pub)':<20}{c:>5}{tok:>11.0f}{user:>12.0f}{ttft:>8.0f}ms"
              f"{'':>9}{h100_cost}")
        for tag, name in RUNS:
            f = RESULTS / f"{tag}_c{c}.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            out = r["output_throughput"]
            costs = "".join(f"  ${cost(p, out):<10.2f}" for p in prices)
            print(f"{name:<20}{c:>5}{out:>11.0f}{1000 / r['median_tpot_ms']:>12.0f}"
                  f"{r['median_ttft_ms']:>8.0f}ms{out / tok:>8.2f}x{costs}")
        print()


if __name__ == "__main__":
    main()
