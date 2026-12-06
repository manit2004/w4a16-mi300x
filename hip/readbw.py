"""Measure achievable HBM read bandwidth on this GPU, for large buffers and for LLM-layer sizes.

Cycles through distinct regions of a 4 GiB buffer so the 256 MB Infinity Cache cannot serve repeats.
Times HIP graphs of back-to-back launches (same overhead our GEMV kernels see in a decode graph).
"""
import ctypes, os, subprocess, sys, tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common import time_graph, measure_bw  # noqa: E402

so = os.path.join(HERE, "libreadbw.so")
if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(os.path.join(HERE, "readbw.hip")):
    tmp = tempfile.mkdtemp()
    subprocess.check_call(["hipcc", "--offload-arch=gfx942", "-O3", "-fPIC", "-shared",
                           os.path.join(HERE, "readbw.hip"), "-o", os.path.join(tmp, "l.so")])
    subprocess.check_call(["cp", os.path.join(tmp, "l.so"), so])
lib = ctypes.CDLL(so)
lib.read_bw.restype = ctypes.c_int
lib.read_bw.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_void_p, ctypes.c_void_p]

CUS = torch.cuda.get_device_properties(0).multi_processor_count
buf = torch.empty(4 << 30, dtype=torch.uint8, device="cuda")
out = torch.zeros(1 << 20, dtype=torch.int32, device="cuda")
copy_bw = measure_bw()
print(f"copy bandwidth (read+write, 2 GiB): {copy_bw:.2f} TB/s   [spec peak 5.3 TB/s]")

# size label -> bytes: whole-tensor reads and the int4 weight bytes of real layers
sizes = {"2 GiB": 2 << 30, "512 MiB": 512 << 20,
         "L70B gate_up int4 (235 MB)": 57344 * 8192 // 2, "L70B down int4 (117 MB)": 8192 * 28672 // 2,
         "L70B o int4 (34 MB)": 8192 * 8192 // 2, "L8B gate_up int4 (59 MB)": 28672 * 4096 // 2,
         "L8B down int4 (29 MB)": 4096 * 14336 // 2, "L8B o int4 (8 MB)": 4096 * 4096 // 2}
print(f"\n{'size':30s} | {'best TB/s':>9s} {'us':>8s} | config")
for label, n in sizes.items():
    n = n // 4096 * 4096
    nc = max(1, (4 << 30) // n)  # distinct regions to cycle through
    best = None
    for U in (1, 2, 4, 8, 16):
        for mult in (1, 2, 4, 8, 16, 32, 0):  # blocks = mult * CUs; 0 = one 16B load per thread (no loop)
            blocks = mult * CUS if mult else -(-n // (16 * 256 * U))
            for nt in (1, 0):
                def mk(i, U=U, blocks=blocks, nt=nt):
                    ptr = buf.data_ptr() + (i % nc) * n
                    return lambda: lib.read_bw(ptr, n, blocks, U, nt, out.data_ptr(),
                                               torch.cuda.current_stream().cuda_stream)
                t = time_graph(mk, nc, reps=max(10, min(100, nc)), trials=3)
                if best is None or t < best[0]:
                    best = (t, f"U={U} blocks={'exact' if mult == 0 else f'{mult}xCU'} nt={nt}")
    print(f"{label:30s} | {n / best[0] / 1e6:9.2f} {best[0]:8.1f} | {best[1]}", flush=True)
