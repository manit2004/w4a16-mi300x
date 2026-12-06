// W4A16 GEMV for small M (1..4) on MI300X (gfx942).
//
// y[M, N] = x[M, K] @ dequant(W)^T, W int4 group-quantized.
//
// Layout (same as AITER gemm_a16w4, so its GPTQ/AWQ converters apply):
//   w      [N, K/2] uint8, byte j of a row = k=2j (bits 0-3) and k=2j+1 (bits 4-7)
//   scales [N, K/G] bf16
//   zeros  [N, K/G] uint8 in 0..15, or null (symmetric, zero = 8)
//   x      [M, K] bf16, y [M, N] bf16
//
// Why it is fast (see ../FINDINGS.md): the profiled bottleneck was the int4->bf16 dequant
// (~5 VALU ops per value). Here a dword of 8 nibbles becomes 4 packed fp16 pairs of (q - zero) with
//   ((w >> 4i) & 0x000F000F) | 0x64006400   -> fp16 pair (1024 + q_i, 1024 + q_{i+4})   [1 v_and_or]
//   minus (1024 + zero) packed               -> exact (q - zero) pair                    [1 v_pk_add_f16]
// then one v_dot2_f32_f16 per pair and per row of x. v2: the (1024 + zero) offset is removed once per
// 32-value chunk via sum(x) instead of a v_pk_add per pair, and row addresses are wave-uniform
// (scalar), giving about 1.4 VALU ops per weight at M=1.
// Activations are converted to fp16 pairs once per 32-value chunk and reused across R rows.
// Each block covers the full K for its rows, so there is one launch and no split-K reduce kernel.
//
// Limits: K % 32 == 0; G % 32 == 0 (G == K allowed); |x| must fit in fp16 (< 65504).
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef uint32_t u4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ h2 bits_h2(uint32_t u) { return __builtin_bit_cast(h2, u); }
__device__ __forceinline__ float bf16lo(uint32_t u) { return __builtin_bit_cast(float, u << 16); }
__device__ __forceinline__ float bf16hi(uint32_t u) { return __builtin_bit_cast(float, u & 0xffff0000u); }
__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
  uint32_t u = __builtin_bit_cast(uint32_t, f);
  u += 0x7fffu + ((u >> 16) & 1u);  // round to nearest even (inputs are finite)
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ h2 pk_f16(float a, float b) {  // exact for bf16 inputs within fp16 range
  return __builtin_bit_cast(h2, __builtin_amdgcn_cvt_pkrtz(a, b));
}

// (a & mask) | magic in one v_and_or_b32. The compiler splits it into v_and + v_or, because a gfx9
// VOP3 instruction can read only one scalar/literal: keep mask in an SGPR and magic in a VGPR.
__device__ __forceinline__ uint32_t and_or(uint32_t a, uint32_t mask, uint32_t magic_v) {
  uint32_t r;
  asm("v_and_or_b32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "s"(mask), "v"(magic_v));
  return r;
}

template <bool NT>
__device__ __forceinline__ u4 load16(const u4* p) {
  if constexpr (NT) return __builtin_nontemporal_load(p);  // weights are streamed once
  else return *p;
}

// Block = 256 threads = ROWSETS row-sets of KT threads. A row-set owns R rows; its KT threads
// split K in chunks of 32 values (16 bytes of weights per row).
template <int M, int R, int KT, bool HAS_ZP, bool NT>
__global__ __launch_bounds__(256) void w4a16_gemv_kernel(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ w,
    const uint16_t* __restrict__ scales, const uint8_t* __restrict__ zeros,
    uint16_t* __restrict__ y, int N, int K, int G) {
  constexpr int ROWSETS = 256 / KT;
  const int tid = threadIdx.x;
  const int tk = tid % KT;
  // KT >= 64, so a wave lies in one row-set: make the row index wave-uniform (scalar address math).
  const int rs = __builtin_amdgcn_readfirstlane(tid / KT);
  const int row0 = (blockIdx.x * ROWSETS + rs) * R;
  const int KC = K / 32;
  const int ngroups = K / G;
  const size_t row_bytes = (size_t)K / 2;

  const uint8_t* wr[R];   // row base pointers (scalar)
  const uint16_t* sr[R];
  const uint8_t* zr[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int row = min(row0 + r, N - 1);
    wr[r] = w + (size_t)row * row_bytes;
    sr[r] = scales + (size_t)row * ngroups;
    zr[r] = HAS_ZP ? zeros + (size_t)row * ngroups : nullptr;
  }
  uint32_t magic = 0x64006400u;  // fp16 1024.0 twice; kept in a VGPR for and_or
  asm volatile("" : "+v"(magic));
  const h2 ones = bits_h2(0x3C003C00u);  // fp16 (1, 1)

  float acc[M][R];
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int r = 0; r < R; ++r) acc[m][r] = 0.f;

  for (int c = tk; c < KC; c += KT) {
    // Issue all weight loads first so R x 16 bytes are in flight per thread.
    u4 wv[R];
#pragma unroll
    for (int r = 0; r < R; ++r)
      wv[r] = load16<NT>(reinterpret_cast<const u4*>(wr[r] + (uint32_t)c * 16u));

    // Activations for this chunk as fp16 pairs (x_i, x_{i+4}) per dword d, matching the weight pairs.
    h2 xp[M][4][4];
    float xsum[M];  // sum of the chunk's 32 activations (fp16-rounded, as used in the dots)
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const u4 xv = *reinterpret_cast<const u4*>(x + (size_t)m * K + (size_t)c * 32 + d * 8);
        xp[m][d][0] = pk_f16(bf16lo(xv.x), bf16lo(xv.z));  // x0, x4
        xp[m][d][1] = pk_f16(bf16hi(xv.x), bf16hi(xv.z));  // x1, x5
        xp[m][d][2] = pk_f16(bf16lo(xv.y), bf16lo(xv.w));  // x2, x6
        xp[m][d][3] = pk_f16(bf16hi(xv.y), bf16hi(xv.w));  // x3, x7
      }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float t = 0.f;
#pragma unroll
      for (int d = 0; d < 4; ++d)
#pragma unroll
        for (int i = 0; i < 4; ++i) t = __builtin_amdgcn_fdot2(xp[m][d][i], ones, t, false);
      xsum[m] = t;
    }

    const int g = (c * 32) / G;  // the 32 values of a chunk lie in one group
#pragma unroll
    for (int r = 0; r < R; ++r) {
      // dots below accumulate (1024 + q) * x; subtract (1024 + zero) * sum(x) once per chunk.
      const float s = bf16lo(sr[r][g]);
      float zb = 1032.f;  // 1024 + 8 (symmetric)
      if constexpr (HAS_ZP) zb = 1024.f + (float)zr[r][g];
      float part[M];
#pragma unroll
      for (int m = 0; m < M; ++m) part[m] = 0.f;
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const uint32_t wd = wv[r][d];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const h2 q = bits_h2(and_or(wd >> (4 * i), 0x000F000Fu, magic));  // (1024+q_i, 1024+q_{i+4})
#pragma unroll
          for (int m = 0; m < M; ++m) part[m] = __builtin_amdgcn_fdot2(q, xp[m][d][i], part[m], false);
        }
      }
#pragma unroll
      for (int m = 0; m < M; ++m) acc[m][r] = __builtin_fmaf(__builtin_fmaf(-zb, xsum[m], part[m]), s, acc[m][r]);
    }
  }

  // Reduce over the KT threads of each row-set: within the wave, then across its waves via LDS.
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float v = acc[m][r];
#pragma unroll
      for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off);
      acc[m][r] = v;
    }
  constexpr int WPR = KT / 64;  // waves per row-set
  const int lane = tid % 64, wave = tid / 64;
  if constexpr (WPR == 1) {
    if (lane == 0) {
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int r = 0; r < R; ++r)
          if (row0 + r < N) y[(size_t)m * N + row0 + r] = f32_to_bf16(acc[m][r]);
    }
  } else {
    __shared__ float sm[4][M * R];
    if (lane == 0) {
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int r = 0; r < R; ++r) sm[wave][m * R + r] = acc[m][r];
    }
    __syncthreads();
    if (lane == 0 && wave % WPR == 0) {
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int r = 0; r < R; ++r) {
          float v = 0.f;
#pragma unroll
          for (int w2 = 0; w2 < WPR; ++w2) v += sm[wave + w2][m * R + r];
          if (row0 + r < N) y[(size_t)m * N + row0 + r] = f32_to_bf16(v);
        }
    }
  }
}

template <int M, int R, int KT, bool ZP, bool NT>
static hipError_t launch(const void* x, const void* w, const void* s, const void* z, void* y,
                         int N, int K, int G, hipStream_t st) {
  constexpr int rows_per_block = (256 / KT) * R;
  dim3 grid((N + rows_per_block - 1) / rows_per_block), block(256);
  hipLaunchKernelGGL((w4a16_gemv_kernel<M, R, KT, ZP, NT>), grid, block, 0, st,
                     (const uint16_t*)x, (const uint8_t*)w, (const uint16_t*)s, (const uint8_t*)z,
                     (uint16_t*)y, N, K, G);
  return hipGetLastError();
}

#define DISPATCH_NT(M_, R_, KT_, ZP_) \
  return nt ? launch<M_, R_, KT_, ZP_, true>(x, w, s, z, y, N, K, G, st) \
            : launch<M_, R_, KT_, ZP_, false>(x, w, s, z, y, N, K, G, st);
#define DISPATCH_ZP(M_, R_, KT_) \
  if (z) { DISPATCH_NT(M_, R_, KT_, true) } else { DISPATCH_NT(M_, R_, KT_, false) }
#define DISPATCH_KT(M_, R_) \
  switch (KT) { case 64: DISPATCH_ZP(M_, R_, 64) case 128: DISPATCH_ZP(M_, R_, 128) \
                case 256: DISPATCH_ZP(M_, R_, 256) default: return hipErrorInvalidValue; }
#define DISPATCH_R(M_) \
  switch (R) { case 1: DISPATCH_KT(M_, 1) case 2: DISPATCH_KT(M_, 2) case 4: DISPATCH_KT(M_, 4) \
               case 8: DISPATCH_KT(M_, 8) default: return hipErrorInvalidValue; }

extern "C" int w4a16_gemv(const void* x, const void* w, const void* s, const void* z, void* y,
                          int M, int N, int K, int G, int R, int KT, int nt, void* stream) {
  hipStream_t st = (hipStream_t)stream;
  if (K % 32 || G % 32 || K % G) return (int)hipErrorInvalidValue;
  switch (M) {
    case 1: DISPATCH_R(1)
    case 2: DISPATCH_R(2)
    case 3: DISPATCH_R(3)
    case 4: DISPATCH_R(4)
    default: return (int)hipErrorInvalidValue;
  }
}
