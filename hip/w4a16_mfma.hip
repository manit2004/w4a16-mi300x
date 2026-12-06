// W4A16 skinny GEMM for 4 < M <= 64 on MI300X (gfx942), using v_mfma_f32_16x16x16f16.
//
// Same inputs as w4a16_gemv.hip (w [N, K/2] uint8, meta [N, K/G] uint32 = bf16 s << 16 | z,
// x [M, K] bf16 or fp16, y [M, N] same dtype as x).
//
// Design:
//  * A wave owns TN x 16 output rows (n) and all M (TM tiles of 16), and walks K in 128-value
//    super-blocks (one quantization group when G = 128). The WPB waves of a block split K;
//    their partial sums are added in LDS (atomics), so there is one launch and no split-K kernel.
//  * MFMA operand layout without a weight pre-shuffle: lane l (n = l % 16, kq = l / 16) loads 16 bytes
//    = 32 consecutive k of its weight row, and turns each dword (8 k values) into fp16 pairs
//    (k_i, k_{i+4}) with one v_and_or_b32 (+ one exact v_pk_add_f16 for the zero point).
//    The MFMA does not care which k sits in which slot as long as A uses the same order, so the
//    activation lane (m = l % 16, kq) packs x in the same (x_i, x_{i+4}) pairs.
//  * Weight dequant (~1.4 VALU ops per value) is shared by all TM tiles, so it does not grow with M.
//  * Scales are applied per group in fp32 on the per-group MFMA accumulator.
//
// Limits: K % 128 == 0; G % 128 == 0; M <= 64; N * K / 2 < 2^32; |x| < 65504 (fp16 range).
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef _Float16 h4 __attribute__((ext_vector_type(4)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef uint32_t u2 __attribute__((ext_vector_type(2)));
typedef uint32_t u4 __attribute__((ext_vector_type(4)));

namespace mfma_impl {
__device__ __forceinline__ h2 bits_h2(uint32_t u) { return __builtin_bit_cast(h2, u); }
__device__ __forceinline__ float bf16lo(uint32_t u) { return __builtin_bit_cast(float, u << 16); }
__device__ __forceinline__ float bf16hi(uint32_t u) { return __builtin_bit_cast(float, u & 0xffff0000u); }
__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
  uint32_t u = __builtin_bit_cast(uint32_t, f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ h2 pk_f16(float a, float b) {
  return __builtin_bit_cast(h2, __builtin_amdgcn_cvt_pkrtz(a, b));
}
__device__ __forceinline__ uint32_t and_or(uint32_t a, uint32_t mask, uint32_t magic_v) {
  uint32_t r;
  asm("v_and_or_b32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "s"(mask), "v"(magic_v));
  return r;
}
template <bool XH>
__device__ __forceinline__ uint16_t to_out(float f) {
  if constexpr (XH) return __builtin_bit_cast(uint16_t, (_Float16)f);
  else return f32_to_bf16(f);
}
__device__ __forceinline__ h4 cat(h2 a, h2 b) {
  u2 v = {__builtin_bit_cast(uint32_t, a), __builtin_bit_cast(uint32_t, b)};
  return __builtin_bit_cast(h4, v);
}
}  // namespace mfma_impl

#define RSRC(p) __builtin_amdgcn_make_buffer_rsrc((void*)(p), (short)0, -1, 0x00020000)

template <int TM, int TN, int WPB, bool NT, bool XH>
__global__ __launch_bounds__(WPB * 64) void w4a16_mfma_kernel(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ w, const uint32_t* __restrict__ meta,
    uint16_t* __restrict__ y, int M, int N, int K, int G) {
  using namespace mfma_impl;
  const int lane = threadIdx.x % 64;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
  const int nl = lane % 16, kq = lane / 16;
  const int n_base = blockIdx.x * 16 * TN;
  const int SB = K / 128;
  const uint32_t ngroups = (uint32_t)(K / G);

  const auto rw = RSRC(w), rm = RSRC(meta), rx = RSRC(x);
  uint32_t voff_w[TN], voff_m[TN], voff_x[TM];
#pragma unroll
  for (int tn = 0; tn < TN; ++tn) {
    const uint32_t row = (uint32_t)min(n_base + tn * 16 + nl, N - 1);
    voff_w[tn] = row * (uint32_t)(K / 2) + (uint32_t)kq * 16u;
    voff_m[tn] = row * ngroups * 4u;
  }
#pragma unroll
  for (int tm = 0; tm < TM; ++tm) {
    const uint32_t m = (uint32_t)min(tm * 16 + nl, M - 1);
    voff_x[tm] = (m * (uint32_t)K + (uint32_t)kq * 32u) * 2u;
  }
  uint32_t magic = 0x64006400u;
  asm volatile("" : "+v"(magic));

  f4 acc[TM][TN];
#pragma unroll
  for (int tm = 0; tm < TM; ++tm)
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) acc[tm][tn] = f4{0.f, 0.f, 0.f, 0.f};

  for (int sb = wave; sb < SB; sb += WPB) {
    u4 bw[TN];
#pragma unroll
    for (int tn = 0; tn < TN; ++tn)
      bw[tn] = __builtin_amdgcn_raw_buffer_load_b128(rw, voff_w[tn] + (uint32_t)sb * 64u, 0, NT ? 2 : 0);
    const uint32_t g = (uint32_t)(sb * 128) / (uint32_t)G;
    uint32_t mt[TN];
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) mt[tn] = __builtin_amdgcn_raw_buffer_load_b32(rm, voff_m[tn] + g * 4u, 0, 0);

    h2 xp[TM][4][4];  // (x_i, x_{i+4}) pairs of the lane's 32 values, per dword d
#pragma unroll
    for (int tm = 0; tm < TM; ++tm)
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const u4 xv = __builtin_amdgcn_raw_buffer_load_b128(rx, voff_x[tm] + (uint32_t)sb * 256u + 16u * d, 0, 0);
        if constexpr (XH) {
          xp[tm][d][0] = bits_h2(__builtin_amdgcn_perm(xv.z, xv.x, 0x05040100u));
          xp[tm][d][1] = bits_h2(__builtin_amdgcn_perm(xv.z, xv.x, 0x07060302u));
          xp[tm][d][2] = bits_h2(__builtin_amdgcn_perm(xv.w, xv.y, 0x05040100u));
          xp[tm][d][3] = bits_h2(__builtin_amdgcn_perm(xv.w, xv.y, 0x07060302u));
        } else {
          xp[tm][d][0] = pk_f16(bf16lo(xv.x), bf16lo(xv.z));
          xp[tm][d][1] = pk_f16(bf16hi(xv.x), bf16hi(xv.z));
          xp[tm][d][2] = pk_f16(bf16lo(xv.y), bf16lo(xv.w));
          xp[tm][d][3] = pk_f16(bf16hi(xv.y), bf16hi(xv.w));
        }
      }

    // Dequantize all TN row tiles first, then interleave the MFMAs over (tn, tm) so consecutive
    // MFMAs are independent (a single accumulator chain would stall on MFMA latency).
    h4 Bop[TN][4][2];
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
      const h2 bias = bits_h2((0x6400u + (mt[tn] & 0xffu)) * 0x10001u);  // fp16 (1024 + z) twice
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const uint32_t wd = bw[tn][d];
        const h2 b0 = bits_h2(and_or(wd, 0x000F000Fu, magic)) - bias;        // (q0-z, q4-z)
        const h2 b1 = bits_h2(and_or(wd >> 4, 0x000F000Fu, magic)) - bias;   // (q1-z, q5-z)
        const h2 b2 = bits_h2(and_or(wd >> 8, 0x000F000Fu, magic)) - bias;   // (q2-z, q6-z)
        const h2 b3 = bits_h2(and_or(wd >> 12, 0x000F000Fu, magic)) - bias;  // (q3-z, q7-z)
        Bop[tn][d][0] = cat(b0, b1);
        Bop[tn][d][1] = cat(b2, b3);
      }
    }
    f4 cg[TM][TN];
#pragma unroll
    for (int tm = 0; tm < TM; ++tm)
#pragma unroll
      for (int tn = 0; tn < TN; ++tn) cg[tm][tn] = f4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int d = 0; d < 4; ++d)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
          const h4 A = cat(xp[tm][d][2 * h], xp[tm][d][2 * h + 1]);
#pragma unroll
          for (int tn = 0; tn < TN; ++tn)
            cg[tm][tn] = __builtin_amdgcn_mfma_f32_16x16x16f16(A, Bop[tn][d][h], cg[tm][tn], 0, 0, 0);
        }
    // D layout: lane l holds rows m = 4 * (l / 16) + r, column n = l % 16 (this lane's weight row).
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
      const float s = __builtin_bit_cast(float, mt[tn] & 0xffff0000u);
#pragma unroll
      for (int tm = 0; tm < TM; ++tm) acc[tm][tn] += s * cg[tm][tn];
    }
  }

  // Combine the WPB waves' partial sums (they split K) and store rows m < M.
  if constexpr (WPB > 1) {
    __shared__ float red[TM * TN * 4 * 64];
    for (int i = threadIdx.x; i < TM * TN * 4 * 64; i += WPB * 64) red[i] = 0.f;
    __syncthreads();
#pragma unroll
    for (int tm = 0; tm < TM; ++tm)
#pragma unroll
      for (int tn = 0; tn < TN; ++tn)
#pragma unroll
        for (int r = 0; r < 4; ++r) atomicAdd(&red[((tm * TN + tn) * 4 + r) * 64 + lane], acc[tm][tn][r]);
    __syncthreads();
    if (wave == 0) {
#pragma unroll
      for (int tm = 0; tm < TM; ++tm)
#pragma unroll
        for (int tn = 0; tn < TN; ++tn)
#pragma unroll
          for (int r = 0; r < 4; ++r) acc[tm][tn][r] = red[((tm * TN + tn) * 4 + r) * 64 + lane];
    }
  }
  if (wave == 0) {
#pragma unroll
    for (int tm = 0; tm < TM; ++tm)
#pragma unroll
      for (int tn = 0; tn < TN; ++tn) {
        const int n = n_base + tn * 16 + nl;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int m = tm * 16 + kq * 4 + r;
          if (m < M && n < N) y[(size_t)m * N + n] = to_out<XH>(acc[tm][tn][r]);
        }
      }
  }
}

template <int TM, int TN, int WPB, bool NT, bool XH>
static hipError_t launch_mfma(const void* x, const void* w, const void* meta, void* y, int M, int N, int K,
                              int G, hipStream_t st) {
  dim3 grid((N + 16 * TN - 1) / (16 * TN)), block(WPB * 64);
  hipLaunchKernelGGL((w4a16_mfma_kernel<TM, TN, WPB, NT, XH>), grid, block, 0, st, (const uint16_t*)x,
                     (const uint8_t*)w, (const uint32_t*)meta, (uint16_t*)y, M, N, K, G);
  return hipGetLastError();
}

#define MF_XH(TM_, TN_, WPB_, NT_) \
  return xh ? launch_mfma<TM_, TN_, WPB_, NT_, true>(x, w, meta, y, M, N, K, G, st) \
            : launch_mfma<TM_, TN_, WPB_, NT_, false>(x, w, meta, y, M, N, K, G, st);
#define MF_NT(TM_, TN_, WPB_) \
  if (nt) { MF_XH(TM_, TN_, WPB_, true) } else { MF_XH(TM_, TN_, WPB_, false) }
#define MF_WPB(TM_, TN_) \
  switch (WPB) { case 4: MF_NT(TM_, TN_, 4) case 8: MF_NT(TM_, TN_, 8) case 16: MF_NT(TM_, TN_, 16) \
                 default: return hipErrorInvalidValue; }
#define MF_TN(TM_) \
  switch (TN) { case 1: MF_WPB(TM_, 1) case 2: MF_WPB(TM_, 2) case 4: MF_WPB(TM_, 4) \
                case 8: MF_WPB(TM_, 8) default: return hipErrorInvalidValue; }

extern "C" int w4a16_mfma(const void* x, const void* w, const void* meta, void* y, int M, int N, int K,
                          int G, int TN, int WPB, int nt, int xh, void* stream) {
  hipStream_t st = (hipStream_t)stream;
  if (M < 1 || M > 64 || K % 128 || G % 128 || K % G) return (int)hipErrorInvalidValue;
  if ((uint64_t)N * (uint64_t)K / 2 >= (1ull << 32)) return (int)hipErrorInvalidValue;
  switch ((M + 15) / 16) {
    case 1: MF_TN(1)
    case 2: MF_TN(2)
    case 3: MF_TN(3)
    case 4: MF_TN(4)
    default: return (int)hipErrorInvalidValue;
  }
}
