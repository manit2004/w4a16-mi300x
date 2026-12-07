// W4A16 streaming GEMV for small M (1..4) on MI300X (gfx942).                       v7
//
// y[M, N] = x[M, K] @ dequant(W)^T, same inputs and dequant math as w4a16_gemv.hip:
//   w    [N, K/2] uint8 (AITER gemm_a16w4 layout), meta [N, K/G] uint32 = bf16 s << 16 | z,
//   x    [M, K] bf16 or fp16, y [M, N] same dtype as x.
//
// Why a new kernel: in v3-v6 every wave loads its rows once, waits, computes, reduces and exits, so
// the dequant/dot work never overlaps a wave's own loads; a load-only variant reached the read floor,
// the full kernel only 55-65% of it inside the model (FINDINGS.md section 9, 70B trace 2026-12-07).
//
// Design (persistent, software-pipelined streaming):
//  * A wave owns a tile of R rows x full K. 64 lanes split K: lane l reads 16 bytes (32 values) of
//    each row per "unit"; one unit covers 2048 values of K. Waves are independent (no LDS, no
//    __syncthreads): the per-row sum is a wave reduction at the end of the tile.
//  * Waves are persistent: wave gw walks tiles gw, gw + TW, gw + 2 TW, ... (TW = total waves), so the
//    unit stream of a wave crosses tile boundaries without a pause.
//  * A ring of D units in registers: while unit u is computed, units u+1 .. u+D-1 are in flight, and
//    unit u+D is requested as soon as slot u is free. Weights, scales and x all ride in the ring.
//  * Lanes past the end of K (K % 2048 != 0) read chunk 0 and use x = 0, so they add nothing.
//
// Limits: K % 32 == 0; G % 32 == 0; K % G == 0; N * K / 2 < 2^32; |x| < 65504 (fp16 range).
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace stream_impl {
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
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
// 8 activations (one 16-byte vector) -> fp16 pairs (x0,x4) (x1,x5) (x2,x6) (x3,x7).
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
}  // namespace stream_impl

#define SRSRC(p) __builtin_amdgcn_make_buffer_rsrc((void*)(p), (short)0, -1, 0x00020000)

template <int M, int R, int D, bool NT, bool XH>
__global__ __launch_bounds__(256) void w4a16_stream_kernel(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ w, const uint32_t* __restrict__ meta,
    uint16_t* __restrict__ y, int N, int K, int G) {
  using namespace stream_impl;
  const int lane = threadIdx.x % 64;
  const int gw = __builtin_amdgcn_readfirstlane(blockIdx.x * 4 + threadIdx.x / 64);
  const int TW = gridDim.x * 4;
  const int T = (N + R - 1) / R;                // tiles
  if (gw >= T) return;
  const int KC = K / 32;                        // 32-value chunks per row
  const int KI = (KC + 63) / 64;                // units per tile
  const int NU = ((T - gw + TW - 1) / TW) * KI;  // units of this wave
  const uint32_t row_bytes = (uint32_t)K / 2;
  const uint32_t ngroups = (uint32_t)(K / G);

  const auto rw = SRSRC(w), rm = SRSRC(meta), rx = SRSRC(x);
  uint32_t magic = 0x64006400u;
  asm volatile("" : "+v"(magic));
  const h2 ones = bits_h2(0x3C003C00u);

  // Ring slots.
  u4 wb[D][R];
  uint32_t mb[D][R];
  u4 xb[D][M][4];
  bool vb[D];

  // Load cursor (tile t, unit i in tile) and compute cursor; both wave-uniform.
  int lt = gw, li = 0;
  int ct = gw, ci = 0;

  auto issue = [&](int s) {
    const int c = li * 64 + lane;
    const bool valid = c < KC;
    const uint32_t cc = valid ? (uint32_t)c : 0u;
    const uint32_t g = cc * 32u / (uint32_t)G;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const uint32_t row = (uint32_t)min(lt * R + r, N - 1);
      wb[s][r] = __builtin_amdgcn_raw_buffer_load_b128(rw, cc * 16u, row * row_bytes, NT ? 2 : 0);
      mb[s][r] = __builtin_amdgcn_raw_buffer_load_b32(rm, g * 4u, row * ngroups * 4u, 0);
    }
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        xb[s][m][j] = __builtin_amdgcn_raw_buffer_load_b128(rx, cc * 64u + 16u * j, (uint32_t)m * (uint32_t)K * 2u, 0);
    vb[s] = valid;
    if (++li == KI) { li = 0; lt += TW; }
  };

  float acc[M][R];
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int r = 0; r < R; ++r) acc[m][r] = 0.f;

  // Prologue: fill the ring.
  // Loads are issued unconditionally (past the end they re-read row N-1, an L2 hit): a conditional
  // issue makes the compiler wait for ALL outstanding loads (s_waitcnt vmcnt(0)) where the paths join,
  // which serializes the ring.
#pragma unroll
  for (int s = 0; s < D; ++s) issue(s);

  for (int u0 = 0; u0 < NU; u0 += D) {
#pragma unroll
    for (int s = 0; s < D; ++s) {
      const int u = u0 + s;
      if (u < NU) {
      // ---- compute slot s
      h2 xp[M][4][4];
      float xs_lo[M], xs_hi[M];
#pragma unroll
      for (int m = 0; m < M; ++m) {
        float tl = 0.f, th = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const u4 xv = vb[s] ? xb[s][m][j] : u4{0u, 0u, 0u, 0u};
          x_pairs<XH>(xv, xp[m][j]);
          tl = __builtin_amdgcn_fdot2(xp[m][j][0], ones, tl, false);
          tl = __builtin_amdgcn_fdot2(xp[m][j][2], ones, tl, false);
          th = __builtin_amdgcn_fdot2(xp[m][j][1], ones, th, false);
          th = __builtin_amdgcn_fdot2(xp[m][j][3], ones, th, false);
        }
        xs_lo[m] = tl;
        xs_hi[m] = th;
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const uint32_t mt = mb[s][r];
        const float sc = __builtin_bit_cast(float, mt & 0xffff0000u);
        const float z = (float)(mt & 0xffu);
        float pa[M], pb[M];
#pragma unroll
        for (int m = 0; m < M; ++m) pa[m] = pb[m] = 0.f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          const uint32_t wd = wb[s][r][d], w8 = wd >> 8;
          const h2 q0 = bits_h2(and_or(wd, 0x000F000Fu, magic));
          const h2 q1 = bits_h2(and_or(wd, 0x00F000F0u, magic));
          const h2 q2 = bits_h2(and_or(w8, 0x000F000Fu, magic));
          const h2 q3 = bits_h2(and_or(w8, 0x00F000F0u, magic));
#pragma unroll
          for (int m = 0; m < M; ++m) {
            pa[m] = __builtin_amdgcn_fdot2(q0, xp[m][d][0], pa[m], false);
            pb[m] = __builtin_amdgcn_fdot2(q1, xp[m][d][1], pb[m], false);
            pa[m] = __builtin_amdgcn_fdot2(q2, xp[m][d][2], pa[m], false);
            pb[m] = __builtin_amdgcn_fdot2(q3, xp[m][d][3], pb[m], false);
          }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
          float t = __builtin_fmaf(-(1024.f + z), xs_lo[m], pa[m]);
          t = __builtin_fmaf(0.0625f, pb[m], t);
          t = __builtin_fmaf(-(64.f + z), xs_hi[m], t);
          acc[m][r] = __builtin_fmaf(t, sc, acc[m][r]);
        }
      }
      // ---- refill slot s with unit u + D (keeps D units in flight)
      // ---- end of tile: reduce over the wave and store
      if (++ci == KI) {
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
          for (int r = 0; r < R; ++r) {
            float v = acc[m][r];
#pragma unroll
            for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off);
            acc[m][r] = v;
          }
        if (lane == 0) {
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int r = 0; r < R; ++r) {
              const int row = ct * R + r;
              if (row < N) y[(size_t)m * N + row] = to_out<XH>(acc[m][r]);
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
          for (int r = 0; r < R; ++r) acc[m][r] = 0.f;
        ci = 0;
        ct += TW;
      }
      }  // u < NU
      issue(s);  // refill slot s with unit u + D (unconditional, see above)
    }
  }
}

static int g_num_cus = 0;

template <int M, int R, int D, bool NT, bool XH>
static hipError_t launch_stream(const void* x, const void* w, const void* meta, void* y, int N, int K, int G,
                                int B, hipStream_t st) {
  if (!g_num_cus) {
    int dev = 0;
    hipGetDevice(&dev);
    hipDeviceGetAttribute(&g_num_cus, hipDeviceAttributeMultiprocessorCount, dev);
    if (g_num_cus <= 0) g_num_cus = 304;
  }
  const int T = (N + R - 1) / R;
  const int need = (T + 3) / 4;  // blocks for one tile per wave
  const int blocks = B > 0 ? min(need, g_num_cus * B) : need;
  hipLaunchKernelGGL((w4a16_stream_kernel<M, R, D, NT, XH>), dim3(blocks), dim3(256), 0, st,
                     (const uint16_t*)x, (const uint8_t*)w, (const uint32_t*)meta, (uint16_t*)y, N, K, G);
  return hipGetLastError();
}

#define S_XH(M_, R_, D_, NT_) \
  return xh ? launch_stream<M_, R_, D_, NT_, true>(x, w, meta, y, N, K, G, B, st) \
            : launch_stream<M_, R_, D_, NT_, false>(x, w, meta, y, N, K, G, B, st);
#define S_NT(M_, R_, D_) \
  if (nt) { S_XH(M_, R_, D_, true) } else { S_XH(M_, R_, D_, false) }
#define S_D(M_, R_) \
  switch (D) { case 1: S_NT(M_, R_, 1) case 2: S_NT(M_, R_, 2) case 3: S_NT(M_, R_, 3) case 4: S_NT(M_, R_, 4) \
               default: return hipErrorInvalidValue; }
#define S_R(M_) \
  switch (R) { case 1: S_D(M_, 1) case 2: S_D(M_, 2) case 4: S_D(M_, 4) case 8: S_D(M_, 8) \
               default: return hipErrorInvalidValue; }

// B: persistent blocks per CU (0: one tile per wave, no persistence).
extern "C" int w4a16_stream(const void* x, const void* w, const void* meta, void* y, int M, int N, int K, int G,
                            int R, int D, int B, int nt, int xh, void* stream) {
  hipStream_t st = (hipStream_t)stream;
  if (K % 32 || G % 32 || K % G) return (int)hipErrorInvalidValue;
  if ((uint64_t)N * (uint64_t)K / 2 >= (1ull << 32)) return (int)hipErrorInvalidValue;
  switch (M) {
    case 1: S_R(1)
    case 2: S_R(2)
    case 3: S_R(3)
    case 4: S_R(4)
    default: return (int)hipErrorInvalidValue;
  }
}
