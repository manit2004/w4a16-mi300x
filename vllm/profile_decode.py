"""Offline decode run for kernel tracing: one prompt (or B prompts) of IN tokens, OUT greedy tokens, same engine
settings as serve_bench.sh (fp16, max-model-len 4096, gpu-memory-utilization 0.85, compile + cudagraphs).

    rocprofv3 --kernel-trace --output-format csv -d DIR -- run.sh profile_decode.py MODEL [--batch B]

Prints the wall-clock decode time per step (prefill excluded) so the trace can be checked against it.
Env as for serving: W4A16_HIP_PLUGIN=0/1, VLLM_ROCM_USE_AITER=1.
"""
import argparse, time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--in-len", type=int, default=1024)
    ap.add_argument("--out-len", type=int, default=256)
    ap.add_argument("--cc", default=None, help="compilation_config as JSON, e.g. '{\"splitting_ops\": []}'")
    ap.add_argument("--attn", default=None, help="attention backend name, e.g. TRITON_ATTN, ROCM_AITER_FA")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    import random

    import json
    kw = {"compilation_config": json.loads(a.cc)} if a.cc else {}
    if a.attn:
        kw["attention_backend"] = a.attn
    llm = LLM(a.model, dtype="float16", max_model_len=4096, gpu_memory_utilization=0.85,
              enable_extensible_kv_cache=False, seed=0, **kw)
    rnd = random.Random(0)
    prompts = [TokensPrompt(prompt_token_ids=[rnd.randrange(1000, 20000) for _ in range(a.in_len)])
               for _ in range(a.batch)]
    sp = SamplingParams(temperature=0, max_tokens=a.out_len, ignore_eos=True)
    sp1 = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True)
    llm.generate(prompts, sp, use_tqdm=False)  # warm-up (compile/graph capture already done at init)
    t0 = time.perf_counter(); llm.generate(prompts, sp1, use_tqdm=False); t_pre = time.perf_counter() - t0
    t0 = time.perf_counter(); llm.generate(prompts, sp, use_tqdm=False); t_all = time.perf_counter() - t0
    step = (t_all - t_pre) / (a.out_len - 1)
    print(f"PROFILE_DECODE batch={a.batch} prefill+1tok {t_pre*1e3:.1f} ms, decode {step*1e3:.3f} ms/step, "
          f"{a.batch/step:.0f} tok/s", flush=True)


if __name__ == "__main__":
    main()
