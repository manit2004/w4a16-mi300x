"""Large-M dense path: fp16 GEMM x[M,K] @ W[N,K]^T on 7B/8B layer shapes, default hipBLASLt heuristic vs
PyTorch TunableOp (benchmarks every hipBLASLt/rocBLAS solution per shape), plus the dequant pass.
    run.sh bench_dense.py [--tunable]      (TunableOp must be set before the first GEMM: separate runs)"""
import os, sys, json, torch
tun = "--tunable" in sys.argv
if tun:
    torch.cuda.tunable.enable(True)
    torch.cuda.tunable.tuning_enable(True)
    torch.cuda.tunable.set_filename("/root/tunableop_results.csv")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w4a16 as k
SH = {"q7 qkv": (4608, 3584), "q7 o": (3584, 3584), "q7 gate_up": (37888, 3584), "q7 down": (3584, 18944),
      "l8 qkv": (6144, 4096), "l8 o": (4096, 4096), "l8 gate_up": (28672, 4096), "l8 down": (4096, 14336)}
Ms = [1024, 2048, 4096, 8192, 16384]

def t(fn, reps=10):
    fn(); torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    best = 1e9
    for _ in range(3):
        s.record()
        for _ in range(reps): fn()
        e.record(); torch.cuda.synchronize(); best = min(best, s.elapsed_time(e) / reps * 1e3)
    return best

rows = []
for name, (N, K) in SH.items():
    w = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device="cuda")
    p = k.prepare(w, torch.rand(N, K // 128, device="cuda") * 0.01, torch.randint(0, 16, (N, K // 128), dtype=torch.uint8, device="cuda"))
    wd = k.dequant(p, torch.float16)
    tdq = t(lambda: k.dequant(p, torch.float16, out=wd))
    for M in Ms:
        x = torch.randn(M, K, device="cuda", dtype=torch.float16)
        tg = t(lambda: x @ wd.t())
        tf = 2 * M * N * K / tg / 1e6
        print(f"{name:12s} M={M:6d} gemm {tg:8.1f} us {tf:6.0f} TFLOPS  dequant {tdq:6.1f} us ({N*K*2.5/tdq/1e6:.2f} TB/s)", flush=True)
        rows.append(dict(layer=name, M=M, gemm_us=tg, tflops=tf, dequant_us=tdq))
json.dump(rows, open(f"/root/bench_dense_{'tun' if tun else 'def'}.json", "w"), indent=1)
