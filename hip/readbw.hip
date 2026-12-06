// Pure-read bandwidth probe: how fast can a kernel stream bytes from HBM on this GPU?
// Each thread issues U independent 16-byte buffer loads per iteration (grid-stride), XORs them,
// and one value per block is written so the loads cannot be removed.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef uint32_t u4 __attribute__((ext_vector_type(4)));
#define RSRC(p) __builtin_amdgcn_make_buffer_rsrc((void*)(p), (short)0, -1, 0x00020000)

template <int U, int AUX>
__global__ __launch_bounds__(256) void read_kernel(const uint8_t* p, uint32_t n16, uint32_t* out) {
  const auto r = RSRC(p);
  const uint32_t stride = gridDim.x * 256u * U;
  u4 acc = {0, 0, 0, 0};
  for (uint32_t i = blockIdx.x * 256u * U + threadIdx.x; i < n16; i += stride) {
    u4 v[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const uint32_t j = i + u * 256u;
      v[u] = j < n16 ? __builtin_amdgcn_raw_buffer_load_b128(r, j * 16u, 0, AUX) : u4{0, 0, 0, 0};
    }
#pragma unroll
    for (int u = 0; u < U; ++u) acc ^= v[u];
  }
  const uint32_t x = acc.x ^ acc.y ^ acc.z ^ acc.w;
  if (x == 0x12345678u) out[blockIdx.x] = x;  // practically never taken; keeps the loads alive
}

template <int U, int AUX>
static int go(const void* p, uint64_t nbytes, int blocks, void* out, hipStream_t st) {
  hipLaunchKernelGGL((read_kernel<U, AUX>), dim3(blocks), dim3(256), 0, st, (const uint8_t*)p,
                     (uint32_t)(nbytes / 16), (uint32_t*)out);
  return (int)hipGetLastError();
}

extern "C" int read_bw(const void* p, uint64_t nbytes, int blocks, int U, int nt, void* out, void* stream) {
  hipStream_t st = (hipStream_t)stream;
  if (nbytes / 16 >= (1ull << 32)) return -1;
#define CASE(U_) case U_: return nt ? go<U_, 2>(p, nbytes, blocks, out, st) : go<U_, 0>(p, nbytes, blocks, out, st);
  switch (U) { CASE(1) CASE(2) CASE(4) CASE(8) CASE(16) default: return -1; }
}
