// W4A16 GEMV for M = 1..2 on MI300X (gfx942), dot products on the matrix cores.         v9
//
// y[M, N] = x[M, K] @ dequant(W)^T, same inputs as w4a16_gemv.hip (AITER gemm_a16w4 layout, no
// pre-shuffle):  w [N, K/2] uint8,  meta [N, K/G] uint32 = bf16 s << 16 | z,  x [M, K] bf16/fp16.
// Group size G must be 128.
//
// Why (FINDINGS.md section 13): v6 at M=1 is ALU-bound (2.45 VALU lane-ops per weight, VALUBusy 70%),
// and its load-only twin streams at 5.0 TB/s only with the "several waves split each row" access
// pattern (KT = 128/256); persistent single-wave-per-row kernels cap at ~4.2 TB/s even without math.
// This kernel keeps that access pattern and moves the dot products to v_mfma_f32_16x16x16f16, so the
// VALU only unpacks int4 -> fp16 (~0.9 ops per weight).
//
// The diagonal trick (M = 1 has no rows for an MFMA to use): a wave owns one 2048-value "unit" of a
// weight row; lane l = n + 16 kq (n = l % 16, kq = l / 16) loads chunk 4 n + kq (32 values, 16 bytes)
// of the unit, so the 4 lanes with the same n hold one quantization group (128 values). Lane l puts
// its own 4 weights in the B operand (column n) and the matching 4 activations in the A operand
// (row n). Then D[n][n] = sum over group n of (1024 + q) x, and the off-diagonal entries are unused.
// A second MFMA with B = ones gives D[n][n] = sum over group n of x, for the zero-point correction:
//     sum (q - z) x s = s (D_qx - (1024 + z) D_x).
// The 16 diagonal entries sit in lanes n + 16 (n / 4), element n % 4.
//
// Block = WPB waves = R rows; the waves split K (wave w takes units w, w + WPB, ...); one LDS reduce.
// Limits: G == 128; K % 128 == 0; N * K / 2 < 2^32; |x| < 65504 (fp16 range).
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace mf1_impl {
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef _Float16 h4 __attribute__((ext_vector_type(4)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef uint32_t u2 __attribute__((ext_vector_type(2)));
typedef uint32_t u4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ h2 bits_h2(uint32_t u) { return __builtin_bit_cast(h2, u); }
__device__ __forceinline__ float bf16lo(uint32_t u) { return __builtin_bit_cast(float, u << 16); }
__device__ __forceinline__ float bf16hi(uint32_t u) { return __builtin_bit_cast(float, u & 0xffff0000u); }
__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
  uint32_t u = __builtin_bit_cast(uint32_t, f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
template <bool XH>
__device__ __forceinline__ uint16_t to_out(float f) {
  if constexpr (XH) return __builtin_bit_cast(uint16_t, (_Float16)f);
  else return f32_to_bf16(f);
}
__device__ __forceinline__ h2 pk_f16(float a, float b) {
  return __builtin_bit_cast(h2, __builtin_amdgcn_cvt_pkrtz(a, b));
}
__device__ __forceinline__ uint32_t and_or(uint32_t a, uint32_t mask, uint32_t magic_v) {
  uint32_t r;
  asm("v_and_or_b32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "s"(mask), "v"(magic_v));
  return r;
}
__device__ __forceinline__ h4 cat(h2 a, h2 b) {
  u2 v = {__builtin_bit_cast(uint32_t, a), __builtin_bit_cast(uint32_t, b)};
  return __builtin_bit_cast(h4, v);
}
// 8 activations -> fp16 pairs (x0,x4) (x1,x5) (x2,x6) (x3,x7), matching the weight unpack order.
template <bool XH>
__device__ __forceinline__ void x_pairs(u4 xv, h2 out[4]) {
  if constexpr (XH) {
    out[0] = bits_h2(__builtin_amdgcn_perm(xv.z, xv.x, 0x05040100u));
    out[1] = bits_h2(__builtin_amdgcn_perm(xv.z, xv.x, 0x07060302u));
    out[2] = bits_h2(__builtin_amdgcn_perm(xv.w, xv.y, 0x05040100u));
    out[3] = bits_h2(__builtin_amdgcn_perm(xv.w, xv.y, 0x07060302u));
  } else {
    out[0] = pk_f16(bf16lo(xv.x), bf16lo(xv.z));
    out[1] = pk_f16(bf16hi(xv.x), bf16hi(xv.z));
    out[2] = pk_f16(bf16lo(xv.y), bf16lo(xv.w));
    out[3] = pk_f16(bf16hi(xv.y), bf16hi(xv.w));
  }
}
__device__ __forceinline__ float pick(f4 v, int i) {  // v[i], i in 0..3 (lane-varying)
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
template <int CTRL>
__device__ __forceinline__ float dpp(float x) {
  return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x), CTRL, 0xF, 0xF, false));
}
__device__ __forceinline__ float wave_sum(float v) {
  v += dpp<0xB1>(v);   // quad_perm [1,0,3,2]
  v += dpp<0x4E>(v);   // quad_perm [2,3,0,1]
  v += dpp<0x141>(v);  // row_half_mirror
  v += dpp<0x140>(v);  // row_mirror
  v += __shfl_xor(v, 16);
  v += __shfl_xor(v, 32);
  return v;
}
}  // namespace mf1_impl

#define MRSRC(p) __builtin_amdgcn_make_buffer_rsrc((void*)(p), (short)0, -1, 0x00020000)

template <int M, int R, int WPB, bool NT, bool XH>
__global__ __launch_bounds__(WPB * 64) void w4a16_mf1_kernel(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ w, const uint32_t* __restrict__ meta,
    uint16_t* __restrict__ y, int N, int K) {
  using namespace mf1_impl;
  const int lane = threadIdx.x % 64;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
  const int n = lane % 16, kq = lane / 16;
  const int cl = 4 * n + kq;                // chunk of this lane within a unit
  const int sel = n % 4;                    // element of D holding the diagonal (in diagonal lanes)
  const bool diag = lane == n + 16 * (n / 4);
  const int row0 = blockIdx.x * R;
  const int KC = K / 32;
  const int KI = (KC + 63) / 64;
  const int ngroups = K / 128;
  const uint32_t row_bytes = (uint32_t)K / 2;

  const auto rw = MRSRC(w), rm = MRSRC(meta), rx = MRSRC(x);
  uint32_t soff_w[R], soff_m[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const uint32_t row = (uint32_t)min(row0 + r, N - 1);
    soff_w[r] = row * row_bytes;
    soff_m[r] = row * (uint32_t)ngroups * 4u;
  }
  uint32_t magic = 0x64006400u;
  asm volatile("" : "+v"(magic));
  const h4 ones = cat(bits_h2(0x3C003C00u), bits_h2(0x3C003C00u));

  float acc[M][R];
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int r = 0; r < R; ++r) acc[m][r] = 0.f;

  for (int u = wave; u < KI; u += WPB) {
    const int c = u * 64 + cl;
    const bool valid = c < KC;
    const uint32_t cc = valid ? (uint32_t)c : 0u;
    const uint32_t g = (uint32_t)min(u * 16 + n, ngroups - 1);
    // Loads: weights, scales, activations (all issued before any math).
    u4 wv[R];
    uint32_t mt[R];
#pragma unroll
    for (int r = 0; r < R; ++r) wv[r] = __builtin_amdgcn_raw_buffer_load_b128(rw, cc * 16u, soff_w[r], NT ? 2 : 0);
#pragma unroll
    for (int r = 0; r < R; ++r) mt[r] = __builtin_amdgcn_raw_buffer_load_b32(rm, g * 4u, soff_m[r], 0);
    u4 xv[M][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        xv[m][j] = __builtin_amdgcn_raw_buffer_load_b128(rx, (cc * 32u + 8u * j) * 2u, (uint32_t)m * (uint32_t)K * 2u, 0);

    // Activations -> MFMA A operands; lanes past the end of K use x = 0.
    h4 A[M][4][2];
    f4 Sx[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
      Sx[m] = f4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const u4 v = valid ? xv[m][j] : u4{0u, 0u, 0u, 0u};
        h2 p[4];
        x_pairs<XH>(v, p);
        A[m][j][0] = cat(p[0], p[1]);  // (x0, x4, x1, x5)
        A[m][j][1] = cat(p[2], p[3]);  // (x2, x6, x3, x7)
      }
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) Sx[m] = __builtin_amdgcn_mfma_f32_16x16x16f16(A[m][j][h], ones, Sx[m], 0, 0, 0);
    }
    // Weights -> MFMA B operands: (1024 + q) as fp16, in the same k order as A.
    h4 B[R][4][2];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t wd = wv[r][j];
        const h2 b0 = bits_h2((wd & 0x000F000Fu) | 0x64006400u);        // (q0, q4)
        const h2 b1 = bits_h2(((wd >> 4) & 0x000F000Fu) | 0x64006400u);   // (q1, q5)
        const h2 b2 = bits_h2(((wd >> 8) & 0x000F000Fu) | 0x64006400u);   // (q2, q6)
        const h2 b3 = bits_h2(((wd >> 12) & 0x000F000Fu) | 0x64006400u);  // (q3, q7)
        B[r][j][0] = cat(b0, b1);
        B[r][j][1] = cat(b2, b3);
      }
    f4 Dq[M][R];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int r = 0; r < R; ++r) Dq[m][r] = f4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
          for (int r = 0; r < R; ++r)  // R * M independent chains, interleaved
            Dq[m][r] = __builtin_amdgcn_mfma_f32_16x16x16f16(A[m][j][h], B[r][j][h], Dq[m][r], 0, 0, 0);
    // Per group: s (D_qx - (1024 + z) D_x), accumulated in the diagonal lanes.
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float s = __builtin_bit_cast(float, mt[r] & 0xffff0000u);
      const float zb = 1024.f + (float)(mt[r] & 0xffu);
#pragma unroll
      for (int m = 0; m < M; ++m)
        acc[m][r] = __builtin_fmaf(s, __builtin_fmaf(-zb, pick(Sx[m], sel), pick(Dq[m][r], sel)), acc[m][r]);
    }
  }

  // Reduce: 16 diagonal lanes per wave, then the WPB waves through LDS.
  __shared__ float red[WPB][M * R];
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float v = wave_sum(diag ? acc[m][r] : 0.f);
      if (lane == 0) red[wave][m * R + r] = v;
    }
  __syncthreads();
  if (threadIdx.x < M * R) {
    const int m = threadIdx.x / R, r = threadIdx.x % R;
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < WPB; ++i) v += red[i][m * R + r];
    if (row0 + r < N) y[(size_t)m * N + row0 + r] = to_out<XH>(v);
  }
}

template <int M, int R, int WPB, bool NT, bool XH>
static hipError_t launch_mf1(const void* x, const void* w, const void* meta, void* y, int N, int K, hipStream_t st) {
  dim3 grid((N + R - 1) / R), block(WPB * 64);
  hipLaunchKernelGGL((w4a16_mf1_kernel<M, R, WPB, NT, XH>), grid, block, 0, st, (const uint16_t*)x,
                     (const uint8_t*)w, (const uint32_t*)meta, (uint16_t*)y, N, K);
  return hipGetLastError();
}

#define F_XH(M_, R_, W_, NT_) \
  return xh ? launch_mf1<M_, R_, W_, NT_, true>(x, w, meta, y, N, K, st) \
            : launch_mf1<M_, R_, W_, NT_, false>(x, w, meta, y, N, K, st);
#define F_NT(M_, R_, W_) \
  if (nt) { F_XH(M_, R_, W_, true) } else { F_XH(M_, R_, W_, false) }
#define F_W(M_, R_) \
  switch (WPB) { case 1: F_NT(M_, R_, 1) case 2: F_NT(M_, R_, 2) case 4: F_NT(M_, R_, 4) case 8: F_NT(M_, R_, 8) \
                 default: return hipErrorInvalidValue; }
#define F_R(M_) \
  switch (R) { case 1: F_W(M_, 1) case 2: F_W(M_, 2) case 4: F_W(M_, 4) default: return hipErrorInvalidValue; }

extern "C" int w4a16_mf1(const void* x, const void* w, const void* meta, void* y, int M, int N, int K, int G,
                         int R, int WPB, int nt, int xh, void* stream) {
  hipStream_t st = (hipStream_t)stream;
  if (G != 128 || K % 128) return (int)hipErrorInvalidValue;
  if ((uint64_t)N * (uint64_t)K / 2 >= (1ull << 32)) return (int)hipErrorInvalidValue;
  switch (M) {
    case 1: F_R(1)
    case 2: F_R(2)
    default: return (int)hipErrorInvalidValue;
  }
}
