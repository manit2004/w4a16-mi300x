// Dequantize our W4A16 layout to a dense fp16/bf16 matrix, for large M (prefill, big batches) where a
// dense GEMM (hipBLASLt) on the dequantized weight beats any skinny kernel.
//   w    [N, K/2] uint8, byte k/2: low nibble = even k, high nibble = odd k
//   meta [N, K/G] int32: bf16 scale bits << 16 | zero point (0..15)
//   out  [N, K] fp16 (xh=1) or bf16 (xh=0), row-major:  out[n,k] = (q[n,k] - z) * s
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

template <bool XH>
__global__ void __launch_bounds__(256) dequant_kernel(const uint32_t* __restrict__ w, const uint32_t* __restrict__ meta,
                                                      uint4* __restrict__ out, int N, int K, int G) {
  const int words = K / 8;  // one uint32 = 8 nibbles = 8 consecutive k
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)N * words) return;
  const int n = (int)(i / words), j = (int)(i % words);
  const uint32_t q = __builtin_nontemporal_load(w + i);
  const uint32_t m = meta[(long long)n * (K / G) + (8 * j) / G];
  const float s = __uint_as_float(m & 0xFFFF0000u);
  const float zs = (float)(m & 0xF) * s;
  uint32_t o[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const float a = (float)((q >> (8 * t)) & 0xF) * s - zs;
    const float b = (float)((q >> (8 * t + 4)) & 0xF) * s - zs;
    if (XH) {
      __half2 h = __floats2half2_rn(a, b);
      o[t] = *reinterpret_cast<uint32_t*>(&h);
    } else {
      __hip_bfloat162 h = __float22bfloat162_rn(make_float2(a, b));
      o[t] = *reinterpret_cast<uint32_t*>(&h);
    }
  }
  out[i] = make_uint4(o[0], o[1], o[2], o[3]);
}

extern "C" int w4a16_dequant(const void* w, const void* meta, void* out, int N, int K, int G, int xh, void* stream) {
  if (K % 8 || G % 8 || K % G) return (int)hipErrorInvalidValue;
  const long long total = (long long)N * (K / 8);
  const int threads = 256;
  const unsigned blocks = (unsigned)((total + threads - 1) / threads);
  hipStream_t st = (hipStream_t)stream;
  if (xh)
    hipLaunchKernelGGL(dequant_kernel<true>, dim3(blocks), dim3(threads), 0, st, (const uint32_t*)w,
                       (const uint32_t*)meta, (uint4*)out, N, K, G);
  else
    hipLaunchKernelGGL(dequant_kernel<false>, dim3(blocks), dim3(threads), 0, st, (const uint32_t*)w,
                       (const uint32_t*)meta, (uint4*)out, N, K, G);
  return (int)hipGetLastError();
}
