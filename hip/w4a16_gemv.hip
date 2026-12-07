// W4A16 GEMV for small M (1..4) on MI300X (gfx942).            v6 (fp16 or bf16 activations)
//
// y[M, N] = x[M, K] @ dequant(W)^T, W int4 group-quantized:  W[n, k] = (q[n, k] - z[n, g]) * s[n, g].
//
// Inputs (prepare them once with w4a16.prepare):
//   w    [N, K/2] uint8, byte j of a row = k=2j (bits 0-3) and k=2j+1 (bits 4-7)   (AITER gemm_a16w4 layout)
//   meta [N, K/G] uint32 = (bf16 bits of s) << 16 | z      (z = 8 for symmetric checkpoints)
//   x    [M, K] bf16 or fp16, y [M, N] same dtype as x
//
// Why it is fast (profiling notes in ../FINDINGS.md):
//  * Dequant: ((w >> 4i) & 0x000F000F) | 0x64006400 is an fp16 pair (1024 + q_i, 1024 + q_{i+4}),
//    one v_and_or_b32 (forced with inline asm: the compiler splits it on gfx9). v_dot2_f32_f16 then
//    accumulates (1024 + q) * x. The (1024 + z) offset is removed once per chunk with sum(x):
//    about 1.4 VALU ops per weight at M=1, against about 5.2 in AITER's Triton kernel.
//  * Activations are converted to fp16 pairs once per chunk and reused across the R rows of a thread.
//  * Buffer loads with the row offset in an SGPR: no per-thread 64-bit address math.
//  * Each block covers the full K for its rows: one launch, no split-K reduce kernel.
//
// Limits: K % (32 * NV) == 0; G % (32 * NV) == 0; N * K / 2 < 2^32; |x| < 65504 (fp16 range).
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
template <bool XH>
__device__ __forceinline__ uint16_t to_out(float f) {  // fp16 or bf16 output bits
  if constexpr (XH) return __builtin_bit_cast(uint16_t, (_Float16)f);
  else return f32_to_bf16(f);
}
// 8 activations (one 16-byte vector) -> fp16 pairs (x0,x4) (x1,x5) (x2,x6) (x3,x7).
// bf16: widen to fp32 and pack-convert (exact within fp16 range). fp16: one byte permute per pair.
template <bool XH>
__device__ __forceinline__ void x_pairs(u4 xv, h2 out[4]);
__device__ __forceinline__ h2 pk_f16(float a, float b) {  // exact for bf16 inputs within fp16 range
  return __builtin_bit_cast(h2, __builtin_amdgcn_cvt_pkrtz(a, b));
}
// (a & mask) | magic in one v_and_or_b32. A gfx9 VOP3 instruction reads at most one SGPR/literal,
// so mask goes in an SGPR and magic in a VGPR (the compiler would otherwise emit v_and + v_or).
__device__ __forceinline__ uint32_t and_or(uint32_t a, uint32_t mask, uint32_t magic_v) {
  uint32_t r;
  asm("v_and_or_b32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "s"(mask), "v"(magic_v));
  return r;
}

template <bool XH>
__device__ __forceinline__ void x_pairs(u4 xv, h2 out[4]) {
  if constexpr (XH) {
    out[0] = bits_h2(__builtin_amdgcn_perm(xv.z, xv.x, 0x05040100u));  // x0, x4
    out[1] = bits_h2(__builtin_amdgcn_perm(xv.z, xv.x, 0x07060302u));  // x1, x5
    out[2] = bits_h2(__builtin_amdgcn_perm(xv.w, xv.y, 0x05040100u));  // x2, x6
    out[3] = bits_h2(__builtin_amdgcn_perm(xv.w, xv.y, 0x07060302u));  // x3, x7
  } else {
    out[0] = pk_f16(bf16lo(xv.x), bf16lo(xv.z));
    out[1] = pk_f16(bf16hi(xv.x), bf16hi(xv.z));
    out[2] = pk_f16(bf16lo(xv.y), bf16lo(xv.w));
    out[3] = pk_f16(bf16hi(xv.y), bf16hi(xv.w));
  }
}

template <int CTRL>
__device__ __forceinline__ float dpp_f(float x) {
  return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x), CTRL, 0xF, 0xF, false));
}
__device__ __forceinline__ float wave_sum(float v) {  // sum over the 64 lanes, valid in every lane
  v += dpp_f<0xB1>(v);   // quad_perm [1,0,3,2]
  v += dpp_f<0x4E>(v);   // quad_perm [2,3,0,1]
  v += dpp_f<0x141>(v);  // row_half_mirror
  v += dpp_f<0x140>(v);  // row_mirror
  v += __shfl_xor(v, 16);
  v += __shfl_xor(v, 32);
  return v;
}

#define RSRC(p) __builtin_amdgcn_make_buffer_rsrc((void*)(p), (short)0, -1, 0x00020000)
// gfx940 cache policy bits: 2 = nt (streamed once)
template <bool NT>
__device__ __forceinline__ u4 ld_w(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff) {
  return __builtin_amdgcn_raw_buffer_load_b128(r, voff, soff, NT ? 2 : 0);
}

// Block = 256 threads = ROWSETS row-sets of KT threads (KT >= 64, so a wave is in one row-set).
// A row-set owns R rows; its threads split K into chunks of VPT = 32 * NV values.
#ifndef W4A16_WPE
#define W4A16_WPE 1  // experiment knob: minimum waves per SIMD the compiler must fit registers for
#endif
// SILU: fused SiLU-and-mul epilogue for a merged gate_up weight (rows [0, N/2) gate, [N/2, N) up):
// a row-set takes R/2 gate rows and the R/2 matching up rows, and writes y[M, N/2] = silu(g) * u.
template <int M, int R, int KT, int NV, bool NT, bool PF, bool XH, bool SILU>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(W4A16_WPE))) void w4a16_gemv_kernel(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ w, const uint32_t* __restrict__ meta,
    uint16_t* __restrict__ y, int N, int K, int G) {
  constexpr int ROWSETS = 256 / KT;
  constexpr int VPT = 32 * NV;   // values per thread per iteration
  constexpr int XV = VPT / 8;    // 16-byte vectors of x (and dwords of w) per chunk
  const int tid = threadIdx.x;
  const int tk = tid % KT;
  const int rs = __builtin_amdgcn_readfirstlane(tid / KT);
  const int rsi = blockIdx.x * ROWSETS + rs;  // row-set index
  const int row0 = rsi * R;
  constexpr int H = SILU ? R / 2 : R;          // outputs per row-set
  const int I = N / 2;                         // SILU: output width
  const int KC = K / VPT;
  const int ngroups = K / G;
  const uint32_t row_bytes = (uint32_t)K / 2;

  const auto rw = RSRC(w), rm = RSRC(meta), rx = RSRC(x);
  uint32_t soff_w[R], soff_m[R];  // wave-uniform row offsets (SGPRs)
#pragma unroll
  for (int r = 0; r < R; ++r) {
    uint32_t row;
    if constexpr (SILU) row = (uint32_t)(r < H ? min(rsi * H + r, I - 1) : min(I + rsi * H + (r - H), N - 1));
    else row = (uint32_t)min(row0 + r, N - 1);
    soff_w[r] = row * row_bytes;
    soff_m[r] = row * (uint32_t)ngroups * 4u;
  }
  uint32_t magic = 0x64006400u;  // fp16 (1024, 1024), kept in a VGPR for and_or
  asm volatile("" : "+v"(magic));
  const h2 ones = bits_h2(0x3C003C00u);

  float acc[M][R];
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int r = 0; r < R; ++r) acc[m][r] = 0.f;

  // PF: software pipelining. The next chunk's weights are requested before this chunk is computed,
  // so a thread's own loads overlap its dequant/dot work (otherwise only other waves hide latency).
  u4 wn[R][NV];
  if constexpr (PF) {
    if (tk < KC) {
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int v = 0; v < NV; ++v) wn[r][v] = ld_w<NT>(rw, (uint32_t)tk * (16u * NV) + 16u * v, soff_w[r]);
    }
  }
  for (int c = tk; c < KC; c += KT) {
    // Weights first: R * NV * 16 bytes in flight per thread.
    u4 wv[R][NV];
    if constexpr (PF) {
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int v = 0; v < NV; ++v) wv[r][v] = wn[r][v];
      const int cn = c + KT;
      if (cn < KC) {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
          for (int v = 0; v < NV; ++v) wn[r][v] = ld_w<NT>(rw, (uint32_t)cn * (16u * NV) + 16u * v, soff_w[r]);
      }
    } else {
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int v = 0; v < NV; ++v) wv[r][v] = ld_w<NT>(rw, (uint32_t)c * (16u * NV) + 16u * v, soff_w[r]);
    }
#ifdef W4A16_LOAD_ONLY  // experiment: same loads and grid, no dequant/dot (bandwidth ceiling of this access pattern)
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int v = 0; v < NV; ++v)
        acc[0][r] += __builtin_bit_cast(float, (wv[r][v].x ^ wv[r][v].y ^ wv[r][v].z ^ wv[r][v].w) & 0x007fffffu);
    continue;
#endif
    const uint32_t g = (uint32_t)(c * VPT) / (uint32_t)G;  // one group per chunk
    uint32_t mt[R];
#pragma unroll
    for (int r = 0; r < R; ++r) mt[r] = __builtin_amdgcn_raw_buffer_load_b32(rm, g * 4u, soff_m[r], 0);

    // Activations as fp16 pairs (x_i, x_{i+4}) per 8-value vector j, matching the weight pairs.
    h2 xp[M][XV][4];
    float xs_lo[M], xs_hi[M];  // sums of x over the pair slots 0,2 (lo) and 1,3 (hi), see below
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float tl = 0.f, th = 0.f;
#pragma unroll
      for (int j = 0; j < XV; ++j) {
        const u4 xv = __builtin_amdgcn_raw_buffer_load_b128(
            rx, (uint32_t)c * (VPT * 2u) + 16u * j, (uint32_t)m * (uint32_t)K * 2u, 0);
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
      const float s = __builtin_bit_cast(float, mt[r] & 0xffff0000u);
      const float z = (float)(mt[r] & 0xffu);
      // One shift per dword: nibbles at bits 0-3 / 16-19 give (1024 + q) pairs ("lo"); nibbles at bits
      // 4-7 / 20-23 are or-ed into the mantissa unshifted and give (1024 + 16 q) pairs ("hi").
      float pa[M], pb[M];
#pragma unroll
      for (int m = 0; m < M; ++m) pa[m] = pb[m] = 0.f;
#pragma unroll
      for (int v = 0; v < NV; ++v)
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          const uint32_t wd = wv[r][v][d], w8 = wd >> 8;
          const h2 q0 = bits_h2(and_or(wd, 0x000F000Fu, magic));  // (1024 + q0, 1024 + q4)
          const h2 q1 = bits_h2(and_or(wd, 0x00F000F0u, magic));  // (1024 + 16 q1, 1024 + 16 q5)
          const h2 q2 = bits_h2(and_or(w8, 0x000F000Fu, magic));  // (1024 + q2, 1024 + q6)
          const h2 q3 = bits_h2(and_or(w8, 0x00F000F0u, magic));  // (1024 + 16 q3, 1024 + 16 q7)
#pragma unroll
          for (int m = 0; m < M; ++m) {
            const int j = v * 4 + d;
            pa[m] = __builtin_amdgcn_fdot2(q0, xp[m][j][0], pa[m], false);
            pb[m] = __builtin_amdgcn_fdot2(q1, xp[m][j][1], pb[m], false);
            pa[m] = __builtin_amdgcn_fdot2(q2, xp[m][j][2], pa[m], false);
            pb[m] = __builtin_amdgcn_fdot2(q3, xp[m][j][3], pb[m], false);
          }
        }
#pragma unroll
      for (int m = 0; m < M; ++m) {
        // sum (q - z) x = pa - (1024 + z) xs_lo + pb / 16 - (64 + z) xs_hi
        float t = __builtin_fmaf(-(1024.f + z), xs_lo[m], pa[m]);
        t = __builtin_fmaf(0.0625f, pb[m], t);
        t = __builtin_fmaf(-(64.f + z), xs_hi[m], t);
        acc[m][r] = __builtin_fmaf(t, s, acc[m][r]);
      }
    }
  }

  // Reduce over the KT threads of each row-set: within the wave, then across its waves via LDS.
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int r = 0; r < R; ++r) {
      acc[m][r] = wave_sum(acc[m][r]);  // DPP within 16-lane rows + 2 swizzles (was 6 ds_bpermute steps)
    }
  constexpr int WPR = KT / 64;  // waves per row-set
  const int lane = tid % 64, wave = tid / 64;
  auto store = [&](float (&fin)[M][R]) {
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int r = 0; r < H; ++r) {
        if constexpr (SILU) {
          const int gi = rsi * H + r;
          const float g = fin[m][r], u = fin[m][r + H];
          if (gi < I) y[(size_t)m * I + gi] = to_out<XH>(g / (1.f + __expf(-g)) * u);
        } else {
          if (row0 + r < N) y[(size_t)m * N + row0 + r] = to_out<XH>(fin[m][r]);
        }
      }
  };
  if constexpr (WPR == 1) {
    if (lane == 0) store(acc);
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
      float fin[M][R];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int r = 0; r < R; ++r) {
          float v = 0.f;
#pragma unroll
          for (int w2 = 0; w2 < WPR; ++w2) v += sm[wave + w2][m * R + r];
          fin[m][r] = v;
        }
      store(fin);
    }
  }
}

template <int M, int R, int KT, int NV, bool NT, bool PF, bool XH, bool SILU>
static hipError_t launch(const void* x, const void* w, const void* meta, void* y, int N, int K, int G,
                         hipStream_t st) {
  if constexpr (SILU) {
    if (R < 2) return hipErrorInvalidValue;
  }
  constexpr int out_per_rowset = SILU ? (R / 2 > 0 ? R / 2 : 1) : R;
  const int outs = SILU ? N / 2 : N;
  const int rowsets = (outs + out_per_rowset - 1) / out_per_rowset;
  dim3 grid((rowsets + 256 / KT - 1) / (256 / KT)), block(256);
  hipLaunchKernelGGL((w4a16_gemv_kernel<M, R, KT, NV, NT, PF, XH, SILU>), grid, block, 0, st, (const uint16_t*)x,
                     (const uint8_t*)w, (const uint32_t*)meta, (uint16_t*)y, N, K, G);
  return hipGetLastError();
}

#define D_XH(M_, R_, KT_, NV_, NT_, PF_) \
  if (silu) { return xh ? launch<M_, R_, KT_, NV_, NT_, PF_, true, true>(x, w, meta, y, N, K, G, st) \
                        : launch<M_, R_, KT_, NV_, NT_, PF_, false, true>(x, w, meta, y, N, K, G, st); } \
  return xh ? launch<M_, R_, KT_, NV_, NT_, PF_, true, false>(x, w, meta, y, N, K, G, st) \
            : launch<M_, R_, KT_, NV_, NT_, PF_, false, false>(x, w, meta, y, N, K, G, st);
#define D_PF(M_, R_, KT_, NV_, NT_) \
  if (pf) { D_XH(M_, R_, KT_, NV_, NT_, true) } else { D_XH(M_, R_, KT_, NV_, NT_, false) }
#define D_NT(M_, R_, KT_, NV_) \
  if (nt) { D_PF(M_, R_, KT_, NV_, true) } else { D_PF(M_, R_, KT_, NV_, false) }
#define D_NV(M_, R_, KT_) \
  if (NV == 1) { D_NT(M_, R_, KT_, 1) } else return hipErrorInvalidValue;
#define D_KT(M_, R_) \
  switch (KT) { case 64: D_NV(M_, R_, 64) case 128: D_NV(M_, R_, 128) case 256: D_NV(M_, R_, 256) \
                default: return hipErrorInvalidValue; }
#define D_R(M_) \
  switch (R) { case 1: D_KT(M_, 1) case 2: D_KT(M_, 2) case 4: D_KT(M_, 4) case 8: D_KT(M_, 8) \
               default: return hipErrorInvalidValue; }

static int gemv_dispatch(const void* x, const void* w, const void* meta, void* y, int M, int N, int K, int G,
                         int R, int KT, int NV, int nt, int pf, int xh, int silu, void* stream) {
  hipStream_t st = (hipStream_t)stream;
  if (silu && (R < 2 || N % 2)) return (int)hipErrorInvalidValue;
  if (NV != 1 && NV != 2) return (int)hipErrorInvalidValue;
  if (K % (32 * NV) || G % (32 * NV) || K % G) return (int)hipErrorInvalidValue;
  if ((uint64_t)N * (uint64_t)K / 2 >= (1ull << 32)) return (int)hipErrorInvalidValue;
  switch (M) {
    case 1: D_R(1)
    case 2: D_R(2)
    case 3: D_R(3)
    case 4: D_R(4)
    default: return (int)hipErrorInvalidValue;
  }
}

extern "C" int w4a16_gemv(const void* x, const void* w, const void* meta, void* y, int M, int N, int K,
                          int G, int R, int KT, int NV, int nt, int pf, int xh, void* stream) {
  return gemv_dispatch(x, w, meta, y, M, N, K, G, R, KT, NV, nt, pf, xh, 0, stream);
}

// y [M, N/2] = silu(x @ W[:N/2]^T) * (x @ W[N/2:]^T) for a merged gate_up weight W [N, K]. R must be >= 2.
extern "C" int w4a16_gemv_silu(const void* x, const void* w, const void* meta, void* y, int M, int N, int K,
                               int G, int R, int KT, int NV, int nt, int pf, int xh, void* stream) {
  return gemv_dispatch(x, w, meta, y, M, N, K, G, R, KT, NV, nt, pf, xh, 1, stream);
}
