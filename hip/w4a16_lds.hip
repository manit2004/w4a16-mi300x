// W4A16 GEMV for M = 1..2 on MI300X (gfx942), x staged in LDS.                          v8
//
// y[M, N] = x[M, K] @ dequant(W)^T, same inputs and dequant math as w4a16_gemv.hip:
//   w [N, K/2] uint8 (AITER gemm_a16w4 layout), meta [N, K/G] uint32 = bf16 s << 16 | z,
//   x [M, K] bf16 or fp16, y [M, N] same dtype as x.
//
// Why: counters on L70B gate_up (M=1) showed v6 at 2.45 VALU lane-ops per weight and VALUBusy 70%:
// at the ~1.45 GHz the GPU runs under this load, 2.8 ops per weight is 100% VALU at 5 TB/s, so v6 is
// ALU-bound, not memory-bound. Overheads on top of the ~1.1 ops of dequant + dot: x converted to fp16
// pairs and summed for every chunk, a 64-lane reduction after every 32 values (KT=256 configs), and
// (v7) masking selects. This kernel removes them:
//  * Each block converts x ONCE into LDS: fp16 pairs (x_i, x_{i+4}) in the order the weight dequant
//    produces them, plus the per-chunk sums the zero-point correction needs; zero-padded to a multiple
//    of 2048 values, so tail lanes read zeros and need no masks. Layout [m][j][chunk] x 16 bytes, so a
//    wave's ds_read_b128 is contiguous (no bank conflicts).
//  * Persistent waves stream tiles of R rows x full K with D units (64 lanes x 16 bytes x R rows)
//    of weights and scales in flight (as v7); the wave reduction (DPP within rows) runs once per tile.
//
// LDS: M * (Kpad * 2 + Kpad / 32 * 8) bytes, Kpad = K rounded up to 2048 (M=1, K=28672: 63 KB).
// Limits: K % 32 == 0; G % 32 == 0; K % G == 0; N * K / 2 < 2^32; |x| < 65504 (fp16 range).
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <type_traits>

namespace lds_impl {
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef uint32_t u4 __attribute__((ext_vector_type(4)));
typedef float f2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ h2 bits_h2(uint32_t u) { return __builtin_bit_cast(h2, u); }
__device__ __forceinline__ uint32_t h2_bits(h2 v) { return __builtin_bit_cast(uint32_t, v); }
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
// Sum over the 64 lanes of a wave (result valid in every lane). DPP within 16-lane rows, then 2 swizzles.
__device__ __forceinline__ float wave_sum(float v) {
  auto dpp = [](float x, auto ctrl) {
    return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x), decltype(ctrl)::value,
                                                                  0xF, 0xF, false));
  };
  v += dpp(v, std::integral_constant<int, 0xB1>{});   // quad_perm [1,0,3,2]
  v += dpp(v, std::integral_constant<int, 0x4E>{});   // quad_perm [2,3,0,1]
  v += dpp(v, std::integral_constant<int, 0x141>{});  // row_half_mirror
  v += dpp(v, std::integral_constant<int, 0x140>{});  // row_mirror
  v += __shfl_xor(v, 16);
  v += __shfl_xor(v, 32);
  return v;
}
}  // namespace lds_impl

#define LRSRC(p) __builtin_amdgcn_make_buffer_rsrc((void*)(p), (short)0, -1, 0x00020000)

template <int M, int R, int D, int WPB, bool NT, bool XH>
__global__ __launch_bounds__(WPB * 64) void w4a16_lds_kernel(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ w, const uint32_t* __restrict__ meta,
    uint16_t* __restrict__ y, int N, int K, int G) {
  using namespace lds_impl;
  extern __shared__ __attribute__((aligned(16))) uint32_t lds[];
  const int lane = threadIdx.x % 64;
  const int KC = K / 32;                 // real 32-value chunks per row
  const int KCP = (KC + 63) / 64 * 64;   // padded to whole units
  const int KI = KCP / 64;               // units per tile
  // LDS layout: pairs [m][j][c] (u4 each, j = 8-value vector within the chunk), then sums [m][c] (f2).
  u4* xp_l = reinterpret_cast<u4*>(lds);
  f2* xs_l = reinterpret_cast<f2*>(lds + (size_t)M * 4 * KCP * 4);
  // Output staging: [wave in block][local tile][r][m] in the output dtype. y is written after the main
  // loop: a global store inside the loop makes the compiler wait for all loads (vmcnt(0)) every iteration.
  const int TPW = (((N + R - 1) / R) + gridDim.x * WPB - 1) / (gridDim.x * WPB);  // max tiles per wave
  uint16_t* ys_l = reinterpret_cast<uint16_t*>(xs_l + (size_t)M * KCP) + (size_t)(threadIdx.x / 64) * TPW * R * M;

  // ---- stage x: one chunk (32 values) per thread-iteration
  {
    const auto rx = LRSRC(x);
    const h2 ones = bits_h2(0x3C003C00u);
    for (int idx = threadIdx.x; idx < M * KCP; idx += WPB * 64) {
      const int m = idx / KCP, c = idx % KCP;
      float tl = 0.f, th = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        u4 xv = {0u, 0u, 0u, 0u};
        if (c < KC) xv = __builtin_amdgcn_raw_buffer_load_b128(rx, (uint32_t)(m * K + c * 32 + j * 8) * 2u, 0, 0);
        h2 pr[4];
        x_pairs<XH>(xv, pr);
        tl = __builtin_amdgcn_fdot2(pr[0], ones, tl, false);
        tl = __builtin_amdgcn_fdot2(pr[2], ones, tl, false);
        th = __builtin_amdgcn_fdot2(pr[1], ones, th, false);
        th = __builtin_amdgcn_fdot2(pr[3], ones, th, false);
        xp_l[(m * 4 + j) * KCP + c] = u4{h2_bits(pr[0]), h2_bits(pr[1]), h2_bits(pr[2]), h2_bits(pr[3])};
      }
      xs_l[m * KCP + c] = f2{tl, th};
    }
  }
  __syncthreads();

  const int gw = __builtin_amdgcn_readfirstlane(blockIdx.x * WPB + threadIdx.x / 64);
  const int TW = gridDim.x * WPB;
  const int T = (N + R - 1) / R;
  if (gw >= T) return;
  const int NU = ((T - gw + TW - 1) / TW) * KI;
  const uint32_t row_bytes = (uint32_t)K / 2;
  const uint32_t ngroups = (uint32_t)(K / G);
  const auto rw = LRSRC(w), rm = LRSRC(meta);
  uint32_t magic = 0x64006400u;
  asm volatile("" : "+v"(magic));

  u4 wb[D][R];
  uint32_t mb[D][R];
  int lt = gw, li = 0;  // load cursor
  int ct = gw, ci = 0;  // compute cursor

  auto issue = [&](int s) {
    const int c = li * 64 + lane;
    const uint32_t cc = c < KC ? (uint32_t)c : 0u;  // tail lanes: any valid address, x there is 0
    const uint32_t g = cc * 32u / (uint32_t)G;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const uint32_t row = (uint32_t)min(lt * R + r, N - 1);
      wb[s][r] = __builtin_amdgcn_raw_buffer_load_b128(rw, cc * 16u, row * row_bytes, NT ? 2 : 0);
      mb[s][r] = __builtin_amdgcn_raw_buffer_load_b32(rm, g * 4u, row * ngroups * 4u, 0);
    }
    if (++li == KI) { li = 0; lt += TW; }
  };

  float acc[M][R];
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int r = 0; r < R; ++r) acc[m][r] = 0.f;

  // Loads are issued unconditionally (past the end they re-read row N-1, an L2 hit): a conditional
  // issue makes the compiler wait for ALL outstanding loads (s_waitcnt vmcnt(0)) where the paths join,
  // which serializes the ring.
#pragma unroll
  for (int s = 0; s < D; ++s) issue(s);

  // Branch-free ring: the unit count is padded to a multiple of D; padding units compute on re-read
  // data and their tiles are past this wave's last tile, so their outputs are never written.
  const int NUP = (NU + D - 1) / D * D;
  for (int u0 = 0; u0 < NUP; u0 += D) {
#pragma unroll
    for (int s = 0; s < D; ++s) {
      {
      const int c = ci * 64 + lane;
      h2 xp[M][4][4];
      float xs_lo[M], xs_hi[M];
#pragma unroll
      for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const u4 v = xp_l[(m * 4 + j) * KCP + c];
          xp[m][j][0] = bits_h2(v.x); xp[m][j][1] = bits_h2(v.y);
          xp[m][j][2] = bits_h2(v.z); xp[m][j][3] = bits_h2(v.w);
        }
        const f2 sv = xs_l[m * KCP + c];
        xs_lo[m] = sv.x;
        xs_hi[m] = sv.y;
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
      if (++ci == KI) {
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
          for (int r = 0; r < R; ++r) acc[m][r] = wave_sum(acc[m][r]);
        if (lane == 0 && ct < T) {
          const int lt_idx = (ct - gw) / TW;
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int r = 0; r < R; ++r) ys_l[(lt_idx * R + r) * M + m] = to_out<XH>(acc[m][r]);
        }
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
          for (int r = 0; r < R; ++r) acc[m][r] = 0.f;
        ci = 0;
        ct += TW;
      }
      }
      issue(s);  // refill slot s with unit u + D (unconditional, see above)
    }
  }
  // Write this wave's outputs (staged in LDS by lane 0 of this wave; same wave, so no barrier needed
  // beyond the LDS ordering of the wave's own instructions).
  const int ntiles = NU / KI;
  for (int i = lane; i < ntiles * R * M; i += 64) {
    const int m = i % M, r = (i / M) % R, tl = i / (M * R);
    const int row = (gw + tl * TW) * R + r;
    if (row < N) y[(size_t)m * N + row] = ys_l[i];
  }
}

static int g_cus = 0;

size_t w4a16_lds_bytes(int M, int K) {  // x pairs + chunk sums (without the output staging)
  const size_t KCP = (size_t)(K / 32 + 63) / 64 * 64;
  return (size_t)M * (KCP * 64 + KCP * 8);
}

template <int M, int R, int D, int WPB, bool NT, bool XH>
static hipError_t launch_lds(const void* x, const void* w, const void* meta, void* y, int N, int K, int G, int B,
                             hipStream_t st) {
  if (!g_cus) {
    int dev = 0;
    hipGetDevice(&dev);
    hipDeviceGetAttribute(&g_cus, hipDeviceAttributeMultiprocessorCount, dev);
    if (g_cus <= 0) g_cus = 304;
  }
  const int T = (N + R - 1) / R;
  const int need = (T + WPB - 1) / WPB;
  const int blocks = min(need, g_cus * max(B, 1));
  const int tpw = (T + blocks * WPB - 1) / (blocks * WPB);
  const size_t lds = w4a16_lds_bytes(M, K) + (size_t)WPB * tpw * R * M * 2;
  if (lds > 65536) return hipErrorInvalidValue;
  hipLaunchKernelGGL((w4a16_lds_kernel<M, R, D, WPB, NT, XH>), dim3(blocks), dim3(WPB * 64), lds, st,
                     (const uint16_t*)x, (const uint8_t*)w, (const uint32_t*)meta, (uint16_t*)y, N, K, G);
  return hipGetLastError();
}

#define L_XH(M_, R_, D_, W_, NT_) \
  return xh ? launch_lds<M_, R_, D_, W_, NT_, true>(x, w, meta, y, N, K, G, B, st) \
            : launch_lds<M_, R_, D_, W_, NT_, false>(x, w, meta, y, N, K, G, B, st);
#define L_NT(M_, R_, D_, W_) \
  if (nt) { L_XH(M_, R_, D_, W_, true) } else { L_XH(M_, R_, D_, W_, false) }
#define L_W(M_, R_, D_) \
  switch (WPB) { case 4: L_NT(M_, R_, D_, 4) case 8: L_NT(M_, R_, D_, 8) case 16: L_NT(M_, R_, D_, 16) \
                 default: return hipErrorInvalidValue; }
#define L_D(M_, R_) \
  switch (D) { case 1: L_W(M_, R_, 1) case 2: L_W(M_, R_, 2) case 3: L_W(M_, R_, 3) case 4: L_W(M_, R_, 4) \
               default: return hipErrorInvalidValue; }
#define L_R(M_) \
  switch (R) { case 2: L_D(M_, 2) case 4: L_D(M_, 4) case 8: L_D(M_, 8) default: return hipErrorInvalidValue; }

// B: persistent blocks per CU (LDS may allow fewer to be resident; the rest queue).
extern "C" int w4a16_lds(const void* x, const void* w, const void* meta, void* y, int M, int N, int K, int G,
                         int R, int D, int WPB, int B, int nt, int xh, void* stream) {
  hipStream_t st = (hipStream_t)stream;
  if (K % 32 || G % 32 || K % G) return (int)hipErrorInvalidValue;
  if ((uint64_t)N * (uint64_t)K / 2 >= (1ull << 32)) return (int)hipErrorInvalidValue;
  switch (M) {
    case 1: L_R(1)
    case 2: L_R(2)
    default: return (int)hipErrorInvalidValue;
  }
}

extern "C" long long w4a16_lds_smem(int M, int K) { return (long long)w4a16_lds_bytes(M, K); }
