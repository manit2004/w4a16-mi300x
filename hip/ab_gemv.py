"""A/B the GEMV of an older libw4a16.so (argv[1]) against the current build: old and new interleaved, best of 4
rounds per shape, to see past the ~10% run-to-run noise of this VF.  run.sh ab_gemv.py OLD.so"""
import os, sys, ctypes, torch, importlib
sys.path.insert(0, '/workspace/w4a16-mi300x/hip')
from common import make_case
from bench_stream import time_cfg
import w4a16
cfgs = {"l70 gate_up": (57344, 8192, dict(R=4, KT=256, NV=1, nt=True, pf=False)), "l70 down": (8192, 28672, dict(R=8, KT=64, NV=1, nt=True, pf=False)),
        "l70 qkv": (10240, 8192, dict(R=4, KT=256, NV=1, nt=True, pf=False)), "l70 o": (8192, 8192, dict(R=2, KT=128, NV=1, nt=True, pf=False)),
        "q7 gate_up": (37888, 3584, dict(R=4, KT=64, NV=1, nt=True, pf=False)), "q7 down": (3584, 18944, dict(R=8, KT=128, NV=1, nt=False, pf=False))}
libs = {"old": ctypes.CDLL(sys.argv[1]), "new": w4a16._LIB}
for k in libs.values():
    k.w4a16_gemv.restype = ctypes.c_int; k.w4a16_gemv.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 10 + [ctypes.c_void_p]
for name, (N, K, cfg) in cfgs.items():
    c = make_case(N, K); p = w4a16.prepare(c["qa"], c["s"])
    ps = [p] + [w4a16._clone(p) for _ in range(max(1, int(1e9 // p.w.numel())))]
    x = torch.randn(1, K, device="cuda", dtype=torch.float16); y = torch.empty(1, N, device="cuda", dtype=torch.float16)
    res = {"old": [], "new": []}
    for rnd in range(4):
        for tag, lib in libs.items():
            w4a16._LIB = lib
            res[tag].append(time_cfg(x, ps, y, cfg, reps=40))
    w4a16._LIB = libs["new"]
    o, n = min(res["old"]), min(res["new"])
    print(f"{name:11s} old {o:6.1f} us  new {n:6.1f} us  x{o/n:.3f}", flush=True)
    del ps; torch.cuda.empty_cache()
