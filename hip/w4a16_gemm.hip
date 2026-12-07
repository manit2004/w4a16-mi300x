// W4A16 GEMM for mid-size M (about 8..256) on MI300X (gfx942): v_mfma_f32_16x16x16f16, x staged in LDS.
//
// Inputs: the GEMV's w [N, K/2] uint8 (two int4 per byte, low nibble = even k) and meta [N, K/G] uint32
// (bf16 scale << 16 | zero), re-tiled once at load time (w4a16.py: tile_for_gemm):
//   wt: [N/16][K/128][64 lanes][16 B], lane = n % 16 + 16 * kq holds row n, k in [32 kq, 32 kq + 32) of the
//       chunk, so one wave load is 1 KB contiguous (the row-major layout made it 16 rows x 64 B: ~1.9 TB/s cap)
//   mt: [N/16][K/G][16] (one 64 B load per wave per group instead of a 16-row gather)
// x [M, K] fp16 or bf16, y [M, N] same dtype as x.
//
// Why a new kernel: w4a16_mfma.hip has every wave re-load and re-convert all of x (at M = 64 the x traffic is
// several times the weight traffic) and only splits K inside a block. Here:
//  * Block = WPB waves splitting N (each wave TN x 16 rows) over one M tile of BM = 16 * TM rows, walking a
//    K range [c0, c1) of 128-value chunks. Grid = (N tiles, split-K SK, M tiles).
//  * Per chunk, the block stages x [BM x 128] in LDS once, already in MFMA A-operand order, plus the per-row
//    chunk sums sx (for the zero point). Double-buffered: one barrier per chunk.
//  * Weights: lane (n = l % 16, kq = l / 16) loads 16 B = 32 k of its row per chunk, prefetched one chunk
//    ahead. Each dword becomes two B operands with 4 bit ops (magic number 0x6400: fp16 1024 + q),
//    shared by all TM tiles. The zero point and the 1024 offset are removed per chunk in fp32:
//    acc += s * (sum_k x (1024 + q) - (1024 + z) * sum_k x).
//  * Split-K partials go to an fp32 workspace; the last block of each output tile (atomic counter) sums them
//    and writes y, then resets its counter, so one launch does it all.
//
// Limits: K % 128 == 0, G % 128 == 0, K % G == 0, N % 16 == 0, N * K / 2 < 2^32, |x| < 65504.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef _Float16 h4 __attribute__((ext_vector_type(4)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef uint32_t u2 __attribute__((ext_vector_type(2)));
typedef uint32_t u4 __attribute__((ext_vector_type(4)));

namespace gemm_impl {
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
template <bool XH>
__device__ __forceinline__ uint16_t to_out(float f) {
  if constexpr (XH) return __builtin_bit_cast(uint16_t, (_Float16)f);
  else return f32_to_bf16(f);
}
template <int CTRL>
__device__ __forceinline__ float dpp_f(float x) {
  return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x), CTRL, 0xF, 0xF, false));
}
__device__ __forceinline__ float row16_sum(float v) {  // sum over each 16-lane DPP row, valid in every lane
  v += dpp_f<0xB1>(v);
  v += dpp_f<0x4E>(v);
  v += dpp_f<0x141>(v);
  v += dpp_f<0x140>(v);
  return v;
}
__device__ __forceinline__ h4 nib(uint32_t wd, int s0, int s1) {  // fp16 (1024 + q) for 4 nibbles
  const uint32_t a = ((wd >> s0) & 0x000F000Fu) | 0x64006400u;
  const uint32_t b = ((wd >> s1) & 0x000F000Fu) | 0x64006400u;
  return __builtin_bit_cast(h4, u2{a, b});
}
}  // namespace gemm_impl

#define RSRC(p) __builtin_amdgcn_make_buffer_rsrc((void*)(p), (short)0, -1, 0x00020000)

// LDS x layout per buffer: [BM rows][32 units of 8 B]; unit u = (d * 2 + h) * 4 + kq holds the 4 fp16 that
// lane kq's A operand needs for dword d, half h; stored at u ^ (m & 15) (conflict-free A reads).
template <int TM, int TN, int WPB, int PD, bool NT, bool XH>
__global__ __launch_bounds__(WPB * 64) void w4a16_gemm_kernel(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ w, const uint32_t* __restrict__ meta,
    uint16_t* __restrict__ y, float* __restrict__ ws, int* __restrict__ cnt, int M, int N, int K, int G, int SK) {
  using namespace gemm_impl;
  constexpr int BM = 16 * TM, NTH = WPB * 64, NU = BM * 16;  // NU: 16-byte x pieces per chunk
  constexpr int PER = (NU + NTH - 1) / NTH;
  __shared__ u2 xs[2][BM * 32];
  __shared__ float sxs[2][BM];
  __shared__ int last_flag;

  const int tid = threadIdx.x, lane = tid % 64;
  const int wave = __builtin_amdgcn_readfirstlane(tid / 64);
  const int nl = lane % 16, kq = lane / 16;
  const int n0 = blockIdx.x * (WPB * 16 * TN) + wave * 16 * TN;
  const int split = blockIdx.y, m0 = blockIdx.z * BM;
  const int C = K / 128;
  const int c0 = split * C / SK, c1 = (split + 1) * C / SK;
  const uint32_t ngroups = (uint32_t)(K / G);

  const auto rw = RSRC(w), rm = RSRC(meta), rx = RSRC(x);
  uint32_t voff_w[TN], voff_m[TN];
#pragma unroll
  for (int tn = 0; tn < TN; ++tn) {
    const uint32_t nt = (uint32_t)min((n0 >> 4) + tn, N / 16 - 1);
    voff_w[tn] = nt * (uint32_t)C * 1024u + (uint32_t)lane * 16u;
    voff_m[tn] = (nt * ngroups * 16u + (uint32_t)nl) * 4u;
  }
  // x staging: piece i (< NU) = row ml = i / 16, j = i % 16 (k offset 8 j in the chunk; kq_s = j / 4, d = j % 4).
  uint32_t voff_x[PER];
  int st_m[PER], st_u0[PER];
#pragma unroll
  for (int p = 0; p < PER; ++p) {
    const int i = (tid + p * NTH) % NU;  // extra threads duplicate a piece (same value, same address)
    const int ml = i / 16, j = i % 16;
    const uint32_t m = (uint32_t)min(m0 + ml, M - 1);
    voff_x[p] = (m * (uint32_t)K + (uint32_t)j * 8u) * 2u;
    st_m[p] = ml;
    st_u0[p] = (j % 4) * 8 + j / 4;  // unit of h = 0; h = 1 is +4
  }

  // Register ring of PD chunks in flight: weights, meta and the x pieces this thread stages.
  u4 wr[PD][TN];
  uint32_t mr[PD][TN];
  u4 xr[PD][PER];
  auto load = [&](int slot, int c) {
#pragma unroll
    for (int p = 0; p < PER; ++p) xr[slot][p] = __builtin_amdgcn_raw_buffer_load_b128(rx, voff_x[p] + (uint32_t)c * 256u, 0, 0);
    const uint32_t g = (uint32_t)(c * 128) / (uint32_t)G;
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
      wr[slot][tn] = __builtin_amdgcn_raw_buffer_load_b128(rw, voff_w[tn] + (uint32_t)c * 1024u, 0, NT ? 2 : 0);
      mr[slot][tn] = __builtin_amdgcn_raw_buffer_load_b32(rm, voff_m[tn] + g * 64u, 0, 0);
    }
  };
  auto stage = [&](int slot, int buf) {
#pragma unroll
    for (int p = 0; p < PER; ++p) {
      const u4 xv = xr[slot][p];
      h2 q0, q1, q2, q3;
      if constexpr (XH) {
        q0 = bits_h2(__builtin_amdgcn_perm(xv.z, xv.x, 0x05040100u));  // x0, x4
        q1 = bits_h2(__builtin_amdgcn_perm(xv.z, xv.x, 0x07060302u));  // x1, x5
        q2 = bits_h2(__builtin_amdgcn_perm(xv.w, xv.y, 0x05040100u));  // x2, x6
        q3 = bits_h2(__builtin_amdgcn_perm(xv.w, xv.y, 0x07060302u));  // x3, x7
      } else {
        q0 = pk_f16(bf16lo(xv.x), bf16lo(xv.z));
        q1 = pk_f16(bf16hi(xv.x), bf16hi(xv.z));
        q2 = pk_f16(bf16lo(xv.y), bf16lo(xv.w));
        q3 = pk_f16(bf16hi(xv.y), bf16hi(xv.w));
      }
      // Row sum of the fp16 values actually fed to the MFMA (so the zero-point correction cancels exactly).
      const h2 ones = {(_Float16)1.f, (_Float16)1.f};
      float s = __builtin_amdgcn_fdot2(q0, ones, 0.f, false);
      s = __builtin_amdgcn_fdot2(q1, ones, s, false);
      s = __builtin_amdgcn_fdot2(q2, ones, s, false);
      s = __builtin_amdgcn_fdot2(q3, ones, s, false);
      s = row16_sum(s);  // the 16 pieces of a row sit in one 16-lane DPP row
      const int ml = st_m[p], sw = ml & 15;
      xs[buf][ml * 32 + (st_u0[p] ^ sw)] = u2{__builtin_bit_cast(uint32_t, q0), __builtin_bit_cast(uint32_t, q1)};
      xs[buf][ml * 32 + ((st_u0[p] + 4) ^ sw)] = u2{__builtin_bit_cast(uint32_t, q2), __builtin_bit_cast(uint32_t, q3)};
      if ((lane & 15) == 0) sxs[buf][ml] = s;
    }
  };

  f4 acc[TM][TN];
#pragma unroll
  for (int tm = 0; tm < TM; ++tm)
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) acc[tm][tn] = f4{0.f, 0.f, 0.f, 0.f};

#pragma unroll
  for (int i = 0; i < PD; ++i) load(i, min(c0 + i, c1 - 1));
  stage(0, 0);
  __syncthreads();
  for (int cb = c0; cb < c1; cb += PD) {
#pragma unroll
    for (int i = 0; i < PD; ++i) {
      const int c = cb + i;
      {  // no branch on c < c1: conditional loads make the compiler drain the whole ring (vmcnt(0));
         // chunks past c1 (padding to a multiple of PD) run with scale 0 on clamped addresses
        const bool valid = c < c1;
        const int buf = (PD % 2 == 0) ? (i & 1) : ((c - c0) & 1);
        constexpr int CH = (TM * TN >= 4) ? 1 : 2;  // independent MFMA chains per tile (latency)
        f4 cg[CH][TM][TN];
#pragma unroll
        for (int ch = 0; ch < CH; ++ch)
#pragma unroll
          for (int tm = 0; tm < TM; ++tm)
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) cg[ch][tm][tn] = f4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          h4 B[TN][2];
#pragma unroll
          for (int tn = 0; tn < TN; ++tn) {
            B[tn][0] = nib(wr[i][tn][d], 0, 4);   // (q0, q4, q1, q5)
            B[tn][1] = nib(wr[i][tn][d], 8, 12);  // (q2, q6, q3, q7)
          }
#pragma unroll
          for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
              const int ml = tm * 16 + nl;
              const h4 A = __builtin_bit_cast(h4, xs[buf][ml * 32 + (((d * 2 + h) * 4 + kq) ^ (ml & 15))]);
#pragma unroll
              for (int tn = 0; tn < TN; ++tn)
                cg[h % CH][tm][tn] = __builtin_amdgcn_mfma_f32_16x16x16f16(A, B[tn][h], cg[h % CH][tm][tn], 0, 0, 0);
            }
        }
        // D layout: lane holds rows m = 4 * kq + e of the tile, column n = nl.
#pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
          const f4 sx = *reinterpret_cast<const f4*>(&sxs[buf][tm * 16 + 4 * kq]);
#pragma unroll
          for (int tn = 0; tn < TN; ++tn) {
            const float s = valid ? __builtin_bit_cast(float, mr[i][tn] & 0xffff0000u) : 0.f;
            const float zb = 1024.f + (float)(mr[i][tn] & 0xffu);
#pragma unroll
            for (int e = 0; e < 4; ++e)
              acc[tm][tn][e] = __builtin_fmaf(
                  s, __builtin_fmaf(-zb, sx[e], CH == 2 ? cg[0][tm][tn][e] + cg[CH - 1][tm][tn][e] : cg[0][tm][tn][e]),
                  acc[tm][tn][e]);
          }
        }
        stage((i + 1) % PD, buf ^ 1);       // x of chunk c + 1 (already in the ring) into the other buffer
        load(i, min(c + PD, c1 - 1));        // refill this slot with chunk c + PD
        __syncthreads();
      }
    }
  }

  if (SK == 1) {
#pragma unroll
    for (int tm = 0; tm < TM; ++tm)
#pragma unroll
      for (int tn = 0; tn < TN; ++tn) {
        const int n = n0 + tn * 16 + nl;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int m = m0 + tm * 16 + 4 * kq + e;
          if (m < M && n < N) y[(size_t)m * N + n] = to_out<XH>(acc[tm][tn][e]);
        }
      }
    return;
  }
  // Split-K: write the partial, the last block of this output tile reduces. No __threadfence(): on gfx942 an
  // agent-scope fence writes back and invalidates the whole L2 (it made split-K slower the more it split).
  // Partials are written through and read around the L2 (system-scope relaxed atomic store / load: sc0 sc1;
  // the raw buffer-store builtin miscompiled here, storing acc[..][0] for every element), the counter is a relaxed system-scope (sc1: an agent-scope one stays in the XCD's own L2)
  // atomic (executed past the L2), and s_waitcnt orders the stores before it.
#pragma unroll
  for (int tm = 0; tm < TM; ++tm)
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
      const int n = n0 + tn * 16 + nl;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int m = m0 + tm * 16 + 4 * kq + e;
        if (m < M && n < N)
          __hip_atomic_store(&ws[((size_t)split * M + m) * N + n], (float)acc[tm][tn][e], __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_SYSTEM);
      }
    }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  __syncthreads();
  const int tile = blockIdx.z * gridDim.x + blockIdx.x;
  if (tid == 0) {
    const int old = __hip_atomic_fetch_add(&cnt[tile], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    last_flag = (old == SK - 1);
  }
  __syncthreads();
  if (!last_flag) return;
#pragma unroll
  for (int tm = 0; tm < TM; ++tm)
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
      const int n = n0 + tn * 16 + nl;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int m = m0 + tm * 16 + 4 * kq + e;
        if (m < M && n < N) {
          float v = acc[tm][tn][e];
          for (int s = 0; s < SK; ++s)
            if (s != split)
              v += __hip_atomic_load(&ws[((size_t)s * M + m) * N + n], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
          y[(size_t)m * N + n] = to_out<XH>(v);
        }
      }
    }
  if (tid == 0) __hip_atomic_store(&cnt[tile], 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

template <int TM, int TN, int WPB, int PD, bool NT, bool XH>
static hipError_t launch_gemm(const void* x, const void* w, const void* meta, void* y, void* ws, void* cnt,
                              int M, int N, int K, int G, int SK, hipStream_t st) {
  constexpr int BN = WPB * 16 * TN;
  dim3 grid((N + BN - 1) / BN, SK, (M + 16 * TM - 1) / (16 * TM)), block(WPB * 64);
  hipLaunchKernelGGL((w4a16_gemm_kernel<TM, TN, WPB, PD, NT, XH>), grid, block, 0, st, (const uint16_t*)x,
                     (const uint8_t*)w, (const uint32_t*)meta, (uint16_t*)y, (float*)ws, (int*)cnt, M, N, K, G, SK);
  return hipGetLastError();
}

#define GM_XH(TM_, TN_, WPB_, PD_)                                                                   \
  return xh ? launch_gemm<TM_, TN_, WPB_, PD_, false, true>(x, w, meta, y, ws, cnt, M, N, K, G, SK, st)   \
            : launch_gemm<TM_, TN_, WPB_, PD_, false, false>(x, w, meta, y, ws, cnt, M, N, K, G, SK, st);
#define GM_PD(TM_, TN_, WPB_) \
  switch (PD) { case 2: GM_XH(TM_, TN_, WPB_, 2) case 4: GM_XH(TM_, TN_, WPB_, 4) \
                default: return hipErrorInvalidValue; }
#define GM_WPB(TM_, TN_) \
  switch (WPB) { case 4: GM_PD(TM_, TN_, 4) case 8: GM_PD(TM_, TN_, 8) default: return hipErrorInvalidValue; }
#define GM_TN(TM_) \
  switch (TN) { case 1: GM_WPB(TM_, 1) case 2: GM_WPB(TM_, 2) case 4: GM_WPB(TM_, 4) \
                default: return hipErrorInvalidValue; }

// ws: fp32 [SK, M, N] scratch (SK > 1 only); cnt: int32 [tiles] zeroed once, left zeroed by the kernel.
extern "C" int w4a16_gemm(const void* x, const void* w, const void* meta, void* y, void* ws, void* cnt, int M,
                          int N, int K, int G, int TM, int TN, int WPB, int SK, int PD, int xh, void* stream) {
  hipStream_t st = (hipStream_t)stream;
  if (M < 1 || K % 128 || G % 128 || K % G || N % 16 || SK < 1 || SK > K / 128) return (int)hipErrorInvalidValue;
  if ((uint64_t)N * (uint64_t)K / 2 >= (1ull << 32)) return (int)hipErrorInvalidValue;
  switch (TM) {
    case 1: GM_TN(1)
    case 2: GM_TN(2)
    case 4: GM_TN(4)
    default: return (int)hipErrorInvalidValue;
  }
}
