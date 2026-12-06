"""Batch-1 decode speed of vLLM on an AWQ model, optionally with our HIP W4A16 kernel plugged in.

python bench_vllm.py [--plugin] [--model ...] [--out-len 256] [--batch 1]

Reports decode tokens/s per sequence (time per output token excluding prefill) and the greedy text,
so runs with and without the plugin can be compared for speed and output.
"""
import argparse, json, os, time

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/workspace/models/Qwen2.5-7B-Instruct-AWQ")
ap.add_argument("--plugin", action="store_true", help="use our HIP W4A16 kernel for AWQ linear layers")
ap.add_argument("--out-len", type=int, default=256)
ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--dtype", default="float16")
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--out", default=None)
args = ap.parse_args()

if args.plugin:
    os.environ["W4A16_HIP_PLUGIN"] = "1"  # the w4a16_vllm plugin (vllm.general_plugins entry point) checks this
else:
    os.environ.pop("W4A16_HIP_PLUGIN", None)

def main():
    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, dtype=args.dtype, max_model_len=2048, gpu_memory_utilization=0.6,
              max_num_seqs=max(8, args.batch), seed=0,
              enable_extensible_kv_cache=False)  # its VMM probe hangs on this SR-IOV GPU
    prompt = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
              "<|im_start|>user\nExplain in a few paragraphs why the sky is blue.<|im_end|>\n<|im_start|>assistant\n")
    sp_long = SamplingParams(temperature=0.0, max_tokens=args.out_len, ignore_eos=True)
    sp_one = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    prompts = [prompt] * args.batch

    llm.generate(prompts, sp_long, use_tqdm=False)  # warm-up (compile / graph capture)
    t_dec = []
    for _ in range(args.repeats):
        t0 = time.perf_counter(); llm.generate(prompts, sp_one, use_tqdm=False); t1 = time.perf_counter()
        outs = llm.generate(prompts, sp_long, use_tqdm=False); t2 = time.perf_counter()
        t_dec.append(((t2 - t1) - (t1 - t0)) / (args.out_len - 1))  # per output token, prefill removed
    ms = min(t_dec) * 1e3
    text = outs[0].outputs[0].text
    ids = list(outs[0].outputs[0].token_ids)
    print(f"RESULT plugin={int(args.plugin)} batch={args.batch} dtype={args.dtype}: "
          f"{ms:.3f} ms/token, {1e3 / ms:.1f} tok/s per sequence ({args.batch * 1e3 / ms:.1f} tok/s total)")
    print("TEXT:", text[:400].replace("\n", " "))
    if args.out:
        json.dump(dict(plugin=args.plugin, batch=args.batch, ms_per_token=ms, token_ids=ids, text=text),
                  open(args.out, "w"), indent=1)


if __name__ == "__main__":  # vLLM starts its engine with multiprocessing spawn
    main()
