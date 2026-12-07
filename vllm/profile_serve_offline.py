"""Offline stand-in for a `vllm bench serve --max-concurrency C` level, for kernel tracing on ROCm
(rocprofv3 only flushes its trace when the traced process exits normally, which `vllm serve` does not do
under a signal). Same engine settings as serve_bench.sh / profile_h100.sh, max_num_seqs = C, and
PPC x C random prompts of 1024 in / 256 out queued at once, so C requests run concurrently and a new one
starts whenever one finishes, as in the closed-loop benchmark.

    rocprofv3 --kernel-trace --output-format csv -d DIR -- run.sh profile_serve_offline.py MODEL --conc C
"""
import argparse, random, time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--conc", type=int, required=True)
    ap.add_argument("--ppc", type=int, default=2)
    ap.add_argument("--attn", default=None)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    kw = {"attention_backend": a.attn} if a.attn else {}
    llm = LLM(a.model, dtype="float16", max_model_len=4096, gpu_memory_utilization=0.85,
              enable_extensible_kv_cache=False, max_num_batched_tokens=16384, max_num_seqs=max(a.conc, 1),
              seed=0, **kw)
    rnd = random.Random(0)
    mk = lambda n: [TokensPrompt(prompt_token_ids=[rnd.randrange(1000, 20000) for _ in range(1024)]) for _ in range(n)]
    sp = SamplingParams(temperature=0, max_tokens=256, ignore_eos=True)
    llm.generate(mk(a.conc), sp, use_tqdm=False)  # warm-up, as --num-warmups C
    time.sleep(8)  # idle gap: marks the measured part in the trace
    n = max(8, a.ppc * a.conc)
    t0 = time.perf_counter(); llm.generate(mk(n), sp, use_tqdm=False); dt = time.perf_counter() - t0
    print(f"PROFILE_SERVE conc={a.conc} prompts={n} out tok/s {n * 256 / dt:.0f}", flush=True)


if __name__ == "__main__":
    main()
