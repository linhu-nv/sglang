#pragma once

// Sparse-MLA decode/verify attention over DeepSeek-V4 paged fp8 pools, SM120.
//
// Same math as `_nsa_prefill_paged_fp8_native_kernel` (triton_sparse_mla.py) at
// qk_scaled=False / pv_rowmax=True: Q quantised per (head, 64-chunk) to e4m3, QK as
// 7 e4m3 chunk dots with the ue8m0 scale folded per chunk plus a bf16 rope dot, online
// softmax over 64-row KV tiles (pool A tiles, then pool B tiles), P re-quantised per
// (head, chunk, tile) with the KV scale folded in, bf16 PV for the rope tail, sink.
//
// What differs is the schedule: one CTA owns one query token and all 64 heads, so each
// KV tile is gathered once per token (the Triton arm gathers it once per 16-head tile),
// whole 576 B rows go through a two-stage cp.async ring, and the mma operands come
// from swizzled shared memory through ldmatrix.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang {

namespace device::sparse_mla_sm120::ptx {

SGL_DEVICE uint32_t to_smem(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

SGL_DEVICE void cp_async_16(uint32_t dst, const void* src, uint32_t src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}

SGL_DEVICE void cp_async_8(uint32_t dst, const void* src, uint32_t src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}

SGL_DEVICE void cp_async_commit_group() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

SGL_DEVICE void cp_async_wait_group_0() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

SGL_DEVICE void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
}

SGL_DEVICE void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
}

// d += a * b, m16n8k32, e4m3 x e4m3 -> f32.
SGL_DEVICE void mma_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// d += a * b, m16n8k16, bf16 x bf16 -> f32.
SGL_DEVICE void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// The Triton arm's fp32 `exp` (ex2.approx of x * log2e) and `/` (div.full); matching
// them keeps Q and P quantisation bitwise identical where the inputs are.
SGL_DEVICE float ex2(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

SGL_DEVICE float div_full(float a, float b) {
  float y;
  asm("div.full.f32 %0, %1, %2;\n" : "=f"(y) : "f"(a), "f"(b));
  return y;
}

// Two fp32 -> packed e4m3x2; `lo` lands in the low byte.
SGL_DEVICE uint32_t cvt_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return static_cast<uint32_t>(r);
}

SGL_DEVICE uint32_t cvt_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

SGL_DEVICE void bar_sync(uint32_t id, uint32_t count) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(count) : "memory");
}

SGL_DEVICE void bar_arrive(uint32_t id, uint32_t count) {
  asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(count) : "memory");
}

}  // namespace device::sparse_mla_sm120::ptx

namespace sparse_mla_sm120 {

using namespace device::sparse_mla_sm120;

constexpr int kHeads = 64;
constexpr int kDNope = 448;
constexpr int kDim = 512;  // q / out row: 448 nope + 64 rope
constexpr int kRowBytes = 576;  // stored row: 448 e4m3 + 64 bf16
constexpr int kChunks16 = kRowBytes / 16;  // 36: 28 nope + 8 rope
constexpr int kBlockN = 64;
constexpr int kThreads = 256;
constexpr int kStageBytes = kBlockN * kRowBytes;
constexpr int kScaleStageBytes = kBlockN * 8;
// Pair exchange: per head group, 32 floats of logits / P per lane plus 2 per-row values.
constexpr int kXFloats = 34;
constexpr int kOffScale = 2 * kStageBytes;
constexpr int kOffValid = kOffScale + 2 * kScaleStageBytes;
constexpr int kOffX = kOffValid + 2 * kBlockN * 4;
constexpr int kSmemBytes = kOffX + 4 * kXFloats * 32 * 4;
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kInv448 = 1.0f / 448.0f;

static_assert(kThreads == 4 * kBlockN, "the loader maps 4 threads to each tile row");
static_assert(kChunks16 == 36, "the swizzle covers 36 16-byte chunks per row");
static_assert(kSmemBytes <= 101376, "sm_120 allows 99 KB of dynamic shared memory per block");

struct Params {
  const uint16_t* __restrict__ q;  // [T, 64, 512] bf16
  const uint8_t* __restrict__ pool_a;
  const int32_t* __restrict__ idx_a;  // [T, topk_a]
  const int32_t* __restrict__ len_a;  // [T]
  const uint8_t* __restrict__ pool_b;
  const int32_t* __restrict__ idx_b;  // [T, topk_b]
  const int32_t* __restrict__ len_b;  // [T]
  const float* __restrict__ sink;  // [64] or null
  uint16_t* __restrict__ out;  // [T, 64, 512] bf16
  int64_t q_stride_t;  // elements
  int64_t out_stride_t;  // elements
  int64_t page_bytes_a;  // page-to-page stride in bytes
  int64_t page_bytes_b;
  int64_t topk_a;
  int64_t topk_b;
  int64_t foot_a;  // page_size * 576: start of the page's scale footer
  int64_t foot_b;
  uint32_t log2_page_a;
  uint32_t log2_page_b;
  float sm_scale;
  // Split-K (max_splits > 1): every CTA plans the split from the lengths and takes work
  // item blockIdx.x; pieces of a split token write unnormalised partials to slot
  // blockIdx.x, which `sparse_mla_verify_sm120_merge` combines.
  float* __restrict__ part_acc;  // [num_sms][64][512] fp32
  float2* __restrict__ part_ml;  // [num_sms][64] (running max, denominator)
  int2* __restrict__ split_info;  // [T] (pieces, first work item)
  int32_t num_tokens;
  int32_t max_splits;
  int32_t num_sms;
};

// Shortest piece worth a partial write and a merge; arbitrary, not swept.
constexpr int32_t kMinPieceTiles = 4;
constexpr int32_t kMaxSplits = 4;

// 16-byte chunk c of tile row r. Rows of one ldmatrix are 8 consecutive tile rows at
// the same logical chunk; the XOR spreads them over all 8 16-byte bank groups.
SGL_DEVICE uint32_t swz(uint32_t r, uint32_t c) {
  return c < 32u ? ((c & ~7u) | ((c ^ r) & 7u)) : (32u | ((c ^ (r >> 1)) & 3u));
}

SGL_DEVICE uint32_t row_addr(uint32_t stage_base, uint32_t r, uint32_t c) {
  return stage_base + r * kRowBytes + swz(r, c) * 16u;
}

// ue8m0 byte -> 2^(min(e, 254) - 127), as the Triton arm's exp2 produces it.
SGL_DEVICE float ue8m0_to_float(uint32_t e) {
  e = e < 254u ? e : 254u;
  return e ? __uint_as_float(e << 23) : __uint_as_float(0x00400000u);
}

SGL_DEVICE float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}

SGL_DEVICE float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

SGL_DEVICE float bf16_bits_to_float(uint32_t bits16) {
  return __uint_as_float(bits16 << 16);
}

// Quantise this lane's share of one 64-wide Q chunk for rows (h0, h0 + 8) into the
// m16n8k32 A fragments of its two k-steps; returns the per-row logit scales.
SGL_DEVICE void quantize_q_chunk(
    const uint16_t* __restrict__ q_row0,
    const uint16_t* __restrict__ q_row1,
    int chunk,
    uint32_t t4,
    float qsc_mul,
    uint32_t (&a)[2][4],
    float (&qsc)[2]) {
  float v[2][2][2][4];  // [row][kstep][half][4]
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const uint16_t* qr = r == 0 ? q_row0 : q_row1;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int d = chunk * 64 + s * 32 + h * 16 + static_cast<int>(t4) * 4;
        const uint2 raw = *reinterpret_cast<const uint2*>(qr + d);
        v[r][s][h][0] = bf16_bits_to_float(raw.x & 0xffffu);
        v[r][s][h][1] = bf16_bits_to_float(raw.x >> 16);
        v[r][s][h][2] = bf16_bits_to_float(raw.y & 0xffffu);
        v[r][s][h][3] = bf16_bits_to_float(raw.y >> 16);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    float amax = 0.0f;
#pragma unroll
    for (int s = 0; s < 2; ++s)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i)
          amax = fmaxf(amax, fabsf(v[r][s][h][i]));
    amax = fmaxf(quad_max(amax), 1e-30f);
    const float inv = ptx::div_full(448.0f, amax);
    qsc[r] = amax * qsc_mul;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t lo = ptx::cvt_e4m3x2(v[r][s][h][0] * inv, v[r][s][h][1] * inv);
        const uint32_t hi = ptx::cvt_e4m3x2(v[r][s][h][2] * inv, v[r][s][h][3] * inv);
        // a0: row g, k 0..15; a1: row g+8, k 0..15; a2: row g, k 16..31; a3: row g+8.
        a[s][h * 2 + r] = lo | (hi << 16);
      }
    }
  }
}

// QK partial for 16 heads x 64 tile rows over nope chunk `chunk`; accumulates into L.
SGL_DEVICE void qk_chunk(
    float (&L)[8][4],
    const uint32_t (&a)[2][4],
    const float (&qsc)[2],
    uint32_t stage_base,
    const uint8_t* __restrict__ sc_stage,
    int chunk,
    uint32_t lane) {
  const uint32_t t4 = lane & 3;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    uint32_t b[4];
    ptx::ldmatrix_x4(b, row_addr(stage_base, j * 8 + (lane & 7), chunk * 4 + (lane >> 3)));
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ptx::mma_e4m3(d, a[0], b[0], b[1]);
    ptx::mma_e4m3(d, a[1], b[2], b[3]);
    const uint32_t col = j * 8 + t4 * 2;
    const float k0 = ue8m0_to_float(sc_stage[col * 8 + chunk]);
    const float k1 = ue8m0_to_float(sc_stage[(col + 1) * 8 + chunk]);
    L[j][0] = fmaf(d[0], qsc[0] * k0, L[j][0]);
    L[j][1] = fmaf(d[1], qsc[0] * k1, L[j][1]);
    L[j][2] = fmaf(d[2], qsc[1] * k0, L[j][2]);
    L[j][3] = fmaf(d[3], qsc[1] * k1, L[j][3]);
  }
}

// acc[cb][parity] covers d = 64 * chunk + 16 * cb + 4 * t4 + {0, 2} (even) / {1, 3} (odd).
SGL_DEVICE void pv_chunk(
    float (&acc)[4][2][4],
    const float (&p)[8][4],
    const float (&alpha)[2],
    uint32_t stage_base,
    const uint8_t* __restrict__ sc_stage,
    int chunk,
    uint32_t lane) {
  const uint32_t t4 = lane & 3;
  float ks[8][2];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint32_t col = j * 8 + t4 * 2;
    ks[j][0] = ue8m0_to_float(sc_stage[col * 8 + chunk]);
    ks[j][1] = ue8m0_to_float(sc_stage[(col + 1) * 8 + chunk]);
  }
  float amax[2] = {0.0f, 0.0f};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    amax[0] = fmaxf(amax[0], fmaxf(p[j][0] * ks[j][0], p[j][1] * ks[j][1]));
    amax[1] = fmaxf(amax[1], fmaxf(p[j][2] * ks[j][0], p[j][3] * ks[j][1]));
  }
  float inv[2], osc[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    amax[r] = fmaxf(quad_max(amax[r]), 1e-30f);
    inv[r] = ptx::div_full(448.0f, amax[r]);
    osc[r] = amax[r] * kInv448;
  }
  // A fragment of k-step s: logical k 4*t4 + i <-> tile rows {32s + 2t4, +1, +8, +9}
  // (a0/a1) and {32s + 16 + 2t4, ...} (a2/a3), i.e. the QK C fragments of n-tiles 4s..4s+3.
  uint32_t a[2][4];
#pragma unroll
  for (int s = 0; s < 2; ++s) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int j0 = 4 * s + 2 * h, j1 = j0 + 1;
      const float k00 = ks[j0][0], k01 = ks[j0][1], k10 = ks[j1][0], k11 = ks[j1][1];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const uint32_t lo = ptx::cvt_e4m3x2((p[j0][2 * r] * k00) * inv[r], (p[j0][2 * r + 1] * k01) * inv[r]);
        const uint32_t hi = ptx::cvt_e4m3x2((p[j1][2 * r] * k10) * inv[r], (p[j1][2 * r + 1] * k11) * inv[r]);
        a[s][h * 2 + r] = lo | (hi << 16);
      }
    }
  }
#pragma unroll
  for (int cb = 0; cb < 4; ++cb) {
    float de[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dodd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      uint32_t x[4];
      // Matrices: tile rows 32s + {0..7, 8..15, 16..23, 24..31} at chunk 4*chunk + cb.
      ptx::ldmatrix_x4_trans(x, row_addr(stage_base, s * 32 + (lane >> 3) * 8 + (lane & 7), chunk * 4 + cb));
      const uint32_t b0e = __byte_perm(x[0], x[1], 0x6420);
      const uint32_t b0o = __byte_perm(x[0], x[1], 0x7531);
      const uint32_t b1e = __byte_perm(x[2], x[3], 0x6420);
      const uint32_t b1o = __byte_perm(x[2], x[3], 0x7531);
      ptx::mma_e4m3(de, a[s], b0e, b1e);
      ptx::mma_e4m3(dodd, a[s], b0o, b1o);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int r = e >> 1;
      acc[cb][0][e] = fmaf(de[e], osc[r], acc[cb][0][e] * alpha[r]);
      acc[cb][1][e] = fmaf(dodd[e], osc[r], acc[cb][1][e] * alpha[r]);
    }
  }
}

template <int kNumChunks>
SGL_DEVICE void store_chunks(
    uint16_t* __restrict__ out_row0,
    uint16_t* __restrict__ out_row1,
    const float (&acc)[kNumChunks][4][2][4],
    int first_chunk,
    const float (&rescale)[2],
    const float (&inv)[2],
    uint32_t t4) {
#pragma unroll
  for (int c = 0; c < kNumChunks; ++c) {
#pragma unroll
    for (int cb = 0; cb < 4; ++cb) {
      const int d = (first_chunk + c) * 64 + cb * 16 + static_cast<int>(t4) * 4;
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        uint16_t* o = r == 0 ? out_row0 : out_row1;
        const float v0 = (acc[c][cb][0][2 * r] * rescale[r]) * inv[r];
        const float v1 = (acc[c][cb][1][2 * r] * rescale[r]) * inv[r];
        const float v2 = (acc[c][cb][0][2 * r + 1] * rescale[r]) * inv[r];
        const float v3 = (acc[c][cb][1][2 * r + 1] * rescale[r]) * inv[r];
        uint2 w;
        w.x = ptx::cvt_bf16x2(v0, v1);
        w.y = ptx::cvt_bf16x2(v2, v3);
        *reinterpret_cast<uint2*>(o + d) = w;
      }
    }
  }
}

struct Smem {
  uint32_t base;  // shared address of the dynamic buffer
  const uint8_t* scales;  // [2][64][8] ue8m0 footers of the two stages
  int32_t* valid;  // [2][64]
  float* x;  // this head group's pair exchange
};

// The KV ring: 4 threads per tile row, 9 16-byte chunks each; part 0 also copies the
// 8-byte scale footer and records the row's validity. Tiles [0, nt_a) come from pool A,
// the rest from pool B, each pool restarting at its own row 0 as the Triton arm does.
struct Loader {
  const Params& p;
  int64_t tok;
  int32_t len_a, len_b, nt_a, nt;
  uint32_t row, part;
  int32_t tb, te;  // this CTA's tiles of the token's list

  SGL_DEVICE int32_t index(int32_t i) const {
    if (i >= te) return -1;
    if (i < nt_a) {
      const int32_t k = i * kBlockN + static_cast<int32_t>(row);
      return k < len_a ? p.idx_a[tok * p.topk_a + k] : -1;
    }
    const int32_t k = (i - nt_a) * kBlockN + static_cast<int32_t>(row);
    return k < len_b ? p.idx_b[tok * p.topk_b + k] : -1;
  }

  SGL_DEVICE void issue(const Smem& sm, int32_t i, int32_t index) const {
    const uint32_t stage = static_cast<uint32_t>(i) & 1u;
    const bool in_a = i < nt_a;
    const uint8_t* pool = in_a ? p.pool_a : p.pool_b;
    const int64_t page_bytes = in_a ? p.page_bytes_a : p.page_bytes_b;
    const uint32_t log2_page = in_a ? p.log2_page_a : p.log2_page_b;
    const int64_t foot = in_a ? p.foot_a : p.foot_b;
    const bool valid = index >= 0;
    const int64_t loc = valid ? index : 0;
    const int64_t page = loc >> log2_page;
    const int64_t in_page = loc & ((int64_t{1} << log2_page) - 1);
    const uint8_t* src_row = pool + page * page_bytes + in_page * kRowBytes;
    const uint32_t stage_base = sm.base + stage * kStageBytes;
    // src-size 0 zero-fills: an empty slot must read as 0, never as stale NaN bytes.
    const uint32_t nbytes = valid ? 16u : 0u;
#pragma unroll
    for (uint32_t k = 0; k < 9; ++k) {
      const uint32_t c = part + 4u * k;
      ptx::cp_async_16(row_addr(stage_base, row, c), src_row + c * 16u, nbytes);
    }
    if (part == 0) {
      const uint8_t* src_sc = pool + page * page_bytes + foot + in_page * 8;
      ptx::cp_async_8(sm.base + kOffScale + stage * kScaleStageBytes + row * 8u, src_sc, valid ? 8u : 0u);
      sm.valid[stage * kBlockN + row] = valid ? 1 : 0;
    }
    ptx::cp_async_commit_group();
  }
};

// Rope QK (bf16) of 16 heads x 64 tile rows, times sm_scale: the first term of the
// upper warps' partial logits, as `tl.dot(q_rope, trans(rope)) * sm_scale` is the
// first term of the Triton arm's.
SGL_DEVICE void qk_rope(float (&L)[8][4], const uint32_t (&qr)[4][4], uint32_t stage_base, float sm_scale, uint32_t lane) {
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      uint32_t b[4];
      ptx::ldmatrix_x4(b, row_addr(stage_base, j * 8 + (lane & 7), 28 + half * 4 + (lane >> 3)));
      ptx::mma_bf16(d, qr[half * 2], b[0], b[1]);
      ptx::mma_bf16(d, qr[half * 2 + 1], b[2], b[3]);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) L[j][e] = d[e] * sm_scale;
  }
}

// Rope PV in bf16: A is P as bf16 straight from the C fragments; acc[mp][half] is the
// n-tile of rope dims 16 * mp + 8 * half + 2 * t4 + {0, 1}.
SGL_DEVICE void pv_rope(
    float (&acc)[4][2][4], const float (&p)[8][4], const float (&alpha)[2], uint32_t stage_base, uint32_t lane) {
  uint32_t pa[4][4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    pa[s][0] = ptx::cvt_bf16x2(p[2 * s][0], p[2 * s][1]);
    pa[s][1] = ptx::cvt_bf16x2(p[2 * s][2], p[2 * s][3]);
    pa[s][2] = ptx::cvt_bf16x2(p[2 * s + 1][0], p[2 * s + 1][1]);
    pa[s][3] = ptx::cvt_bf16x2(p[2 * s + 1][2], p[2 * s + 1][3]);
  }
  const uint32_t mi = lane >> 3;
#pragma unroll
  for (int mp = 0; mp < 4; ++mp) {
    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      uint32_t b[4];
      // Matrices: rows 16s + {0..7, 8..15} at rope chunks 28 + 2mp, then 28 + 2mp + 1.
      ptx::ldmatrix_x4_trans(b, row_addr(stage_base, s * 16 + (mi & 1) * 8 + (lane & 7), 28 + mp * 2 + (mi >> 1)));
      ptx::mma_bf16(d0, pa[s], b[0], b[1]);
      ptx::mma_bf16(d1, pa[s], b[2], b[3]);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      acc[mp][0][e] = acc[mp][0][e] * alpha[e >> 1] + d0[e];
      acc[mp][1][e] = acc[mp][1][e] * alpha[e >> 1] + d1[e];
    }
  }
}

// Online softmax over one tile, lower warps only: L holds the full logits on entry and
// P on exit; updates (m, l) and returns alpha.
SGL_DEVICE void softmax_tile(
    float (&L)[8][4], const int32_t* valid_stage, float (&m_run)[2], float (&l_run)[2], float (&alpha)[2], uint32_t t4) {
  float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int2 v = *reinterpret_cast<const int2*>(valid_stage + j * 8 + t4 * 2);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int vv = (e & 1) ? v.y : v.x;
      L[j][e] = vv ? L[j][e] : -INFINITY;
      mx[e >> 1] = fmaxf(mx[e >> 1], L[j][e]);
    }
  }
  float m_safe[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const float m_new = fmaxf(m_run[r], quad_max(mx[r]));
    // Guards a tile whose slots are all empty, where m_new is still -inf.
    m_safe[r] = m_new == -INFINITY ? 0.0f : m_new;
    alpha[r] = ptx::ex2((m_run[r] - m_safe[r]) * kLog2e);
    m_run[r] = m_new;
  }
  float sum[2] = {0.0f, 0.0f};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      L[j][e] = ptx::ex2((L[j][e] - m_safe[e >> 1]) * kLog2e);
      sum[e >> 1] += L[j][e];
    }
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) l_run[r] = fmaf(l_run[r], alpha[r], quad_sum(sum[r]));
}

// Unnormalised accumulators of one piece, plus its (m, l) per head; no sink.
template <bool kUpper, int kNumChunks>
SGL_DEVICE void write_partial(
    const Params& p,
    int32_t slot,
    uint32_t h0,
    uint32_t t4,
    const float (&acc)[kNumChunks][4][2][4],
    const float (&acc_rope)[4][2][4],
    const float (&m_run)[2],
    const float (&l_run)[2]) {
  constexpr int kFirstChunk = kUpper ? 4 : 0;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    float* row = p.part_acc + (static_cast<int64_t>(slot) * kHeads + h0 + 8 * r) * kDim;
#pragma unroll
    for (int c = 0; c < kNumChunks; ++c) {
#pragma unroll
      for (int cb = 0; cb < 4; ++cb) {
        const int d = (kFirstChunk + c) * 64 + cb * 16 + static_cast<int>(t4) * 4;
        *reinterpret_cast<float4*>(row + d) =
            make_float4(acc[c][cb][0][2 * r], acc[c][cb][1][2 * r], acc[c][cb][0][2 * r + 1], acc[c][cb][1][2 * r + 1]);
      }
    }
    if constexpr (kUpper) {
#pragma unroll
      for (int mp = 0; mp < 4; ++mp)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int d = kDNope + mp * 16 + half * 8 + static_cast<int>(t4) * 2;
          *reinterpret_cast<float2*>(row + d) = make_float2(acc_rope[mp][half][2 * r], acc_rope[mp][half][2 * r + 1]);
        }
    } else {
      if (t4 == 0) p.part_ml[static_cast<int64_t>(slot) * kHeads + h0 + 8 * r] = make_float2(m_run[r], l_run[r]);
    }
  }
}

// A token's list lengths, clamped to [0, topk] as the Triton arm masks them.
SGL_DEVICE int2 token_lens(const Params& p, int64_t t) {
  const int32_t la = min(max(p.len_a[t], 0), static_cast<int32_t>(p.topk_a));
  const int32_t lb = p.idx_b != nullptr ? min(max(p.len_b[t], 0), static_cast<int32_t>(p.topk_b)) : 0;
  return make_int2(la, lb);
}

SGL_DEVICE int32_t token_tiles(const Params& p, int32_t t) {
  const int2 len = token_lens(p, t);
  return (len.x + kBlockN - 1) / kBlockN + (len.y + kBlockN - 1) / kBlockN;
}

// Block-wide reductions; every thread gets the result. `red` holds one int per warp.
SGL_DEVICE int32_t block_sum(int32_t v, int32_t* red, uint32_t warp, uint32_t lane) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if (lane == 0) red[warp] = v;
  ptx::bar_sync(0, kThreads);
  v = 0;
#pragma unroll
  for (int w = 0; w < kThreads / 32; ++w) v += red[w];
  ptx::bar_sync(0, kThreads);
  return v;
}

SGL_DEVICE int32_t block_max(int32_t v, int32_t* red, uint32_t warp, uint32_t lane) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
  if (lane == 0) red[warp] = v;
  ptx::bar_sync(0, kThreads);
#pragma unroll
  for (int w = 0; w < kThreads / 32; ++w) v = max(v, red[w]);
  ptx::bar_sync(0, kThreads);
  return v;
}

// Split plan, computed identically by every CTA from the lengths alone, one token per
// thread: the shortest piece length (in tiles) whose sum_t ceil(n_t / len) work items
// fit num_sms CTAs, so every item is resident at once. Items are numbered token-major,
// so the working CTAs are the lowest block ids and the hardware dispatches them first.
// Returns this CTA's (token, piece, pieces, first item of the token); token -1 is idle.
SGL_DEVICE int4 plan_split(const Params& p, int32_t* red, uint32_t tid) {
  const uint32_t warp = tid >> 5, lane = tid & 31;
  const bool has_tok = static_cast<int32_t>(tid) < p.num_tokens;
  const int32_t n = has_tok ? token_tiles(p, static_cast<int32_t>(tid)) : 0;
  const int32_t max_n = block_max(n, red, warp, lane);
  // Never more than max_splits pieces; one piece per token always fits (T <= num_sms).
  int32_t lo = max(kMinPieceTiles, (max_n + p.max_splits - 1) / p.max_splits);
  int32_t hi = max(lo, max_n);
  while (lo < hi) {
    const int32_t mid = (lo + hi) >> 1;
    const int32_t items = block_sum(has_tok ? max(1, (n + mid - 1) / mid) : 0, red, warp, lane);
    if (items <= p.num_sms) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  const int32_t pieces = has_tok ? max(1, (n + hi - 1) / hi) : 0;
  int32_t incl = pieces;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int32_t up = __shfl_up_sync(0xffffffffu, incl, o);
    if (static_cast<int32_t>(lane) >= o) incl += up;
  }
  if (lane == 31) red[8 + warp] = incl;
  if (tid == 0) red[16] = -1;
  ptx::bar_sync(0, kThreads);
  int32_t first = incl - pieces;
  for (uint32_t w = 0; w < warp; ++w) first += red[8 + w];
  const int32_t item = static_cast<int32_t>(blockIdx.x);
  if (item >= first && item < first + pieces) {
    red[16] = static_cast<int32_t>(tid);
    red[17] = item - first;
    red[18] = pieces;
    red[19] = first;
  }
  ptx::bar_sync(0, kThreads);
  return make_int4(red[16], red[17], red[18], red[19]);
}

template <bool kUpper>
SGL_DEVICE void attend(const Params& p, const Smem& sm, const Loader& ld, uint32_t warp, uint32_t lane, int32_t slot) {
  constexpr int kNumChunks = kUpper ? 3 : 4;
  constexpr int kFirstChunk = kUpper ? 4 : 0;
  const uint32_t g = lane >> 2, t4 = lane & 3;
  const uint32_t hg = warp & 3;
  const uint32_t h0 = hg * 16 + g;
  const int64_t tok = ld.tok;
  const uint32_t bar_logits = 1 + hg, bar_probs = 5 + hg;

  int32_t next_index = ld.index(ld.tb);
  if (ld.tb < ld.te) ld.issue(sm, ld.tb, next_index);
  next_index = ld.index(ld.tb + 1);

  // ---- Q, quantised once per program and held as A fragments.
  const uint16_t* q_row0 = p.q + tok * p.q_stride_t + static_cast<int64_t>(h0) * kDim;
  const uint16_t* q_row1 = q_row0 + 8 * kDim;
  const float qsc_mul = ptx::div_full(p.sm_scale, 448.0f);
  uint32_t qa[kNumChunks][2][4];
  float qsc[kNumChunks][2];
#pragma unroll
  for (int c = 0; c < kNumChunks; ++c) {
    quantize_q_chunk(q_row0, q_row1, kFirstChunk + c, t4, qsc_mul, qa[c], qsc[c]);
  }
  uint32_t qr[4][4];
  if constexpr (kUpper) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int d = kDNope + s * 16 + static_cast<int>(t4) * 2;
      qr[s][0] = *reinterpret_cast<const uint32_t*>(q_row0 + d);
      qr[s][1] = *reinterpret_cast<const uint32_t*>(q_row1 + d);
      qr[s][2] = *reinterpret_cast<const uint32_t*>(q_row0 + d + 8);
      qr[s][3] = *reinterpret_cast<const uint32_t*>(q_row1 + d + 8);
    }
  }

  float acc[kNumChunks][4][2][4];
  float acc_rope[4][2][4];
#pragma unroll
  for (int c = 0; c < kNumChunks; ++c)
#pragma unroll
    for (int cb = 0; cb < 4; ++cb)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[c][cb][0][e] = acc[c][cb][1][e] = 0.0f;
#pragma unroll
  for (int mp = 0; mp < 4; ++mp)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc_rope[mp][0][e] = acc_rope[mp][1][e] = 0.0f;
  float m_run[2] = {-INFINITY, -INFINITY};
  float l_run[2] = {0.0f, 0.0f};

  for (int32_t i = ld.tb; i < ld.te; ++i) {
    ptx::cp_async_wait_group_0();
    // Tile i is visible to every warp, and every warp is done with tile i - 1, whose
    // stage tile i + 1 now refills.
    ptx::bar_sync(0, kThreads);
    if (i + 1 < ld.te) {
      ld.issue(sm, i + 1, next_index);
      next_index = ld.index(i + 2);
    }
    const uint32_t stage = static_cast<uint32_t>(i) & 1u;
    const uint32_t stage_base = sm.base + stage * kStageBytes;
    const uint8_t* sc_stage = sm.scales + stage * kScaleStageBytes;

    float L[8][4];
    float alpha[2];
    if constexpr (kUpper) {
      qk_rope(L, qr, stage_base, p.sm_scale, lane);
#pragma unroll
      for (int c = 0; c < kNumChunks; ++c) {
        qk_chunk(L, qa[c], qsc[c], stage_base, sc_stage, kFirstChunk + c, lane);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) sm.x[(j * 4 + e) * 32 + lane] = L[j][e];
      ptx::bar_arrive(bar_logits, 64);
      ptx::bar_sync(bar_probs, 64);
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) L[j][e] = sm.x[(j * 4 + e) * 32 + lane];
      alpha[0] = sm.x[32 * 32 + lane];
      alpha[1] = sm.x[33 * 32 + lane];
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) L[j][e] = 0.0f;
#pragma unroll
      for (int c = 0; c < kNumChunks; ++c) {
        qk_chunk(L, qa[c], qsc[c], stage_base, sc_stage, kFirstChunk + c, lane);
      }
      ptx::bar_sync(bar_logits, 64);
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) L[j][e] += sm.x[(j * 4 + e) * 32 + lane];
      softmax_tile(L, sm.valid + stage * kBlockN, m_run, l_run, alpha, t4);
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) sm.x[(j * 4 + e) * 32 + lane] = L[j][e];
      sm.x[32 * 32 + lane] = alpha[0];
      sm.x[33 * 32 + lane] = alpha[1];
      ptx::bar_arrive(bar_probs, 64);
    }

#pragma unroll
    for (int c = 0; c < kNumChunks; ++c) {
      pv_chunk(acc[c], L, alpha, stage_base, sc_stage, kFirstChunk + c, lane);
    }
    if constexpr (kUpper) pv_rope(acc_rope, L, alpha, stage_base, lane);
  }

  if (slot >= 0) {
    write_partial<kUpper>(p, slot, h0, t4, acc, acc_rope, m_run, l_run);
    return;
  }

  // ---- epilogue: sink, normalise, store. The lower warp of a pair owns (m, l).
  ptx::bar_sync(0, kThreads);
  float rescale[2], inv[2];
  if constexpr (!kUpper) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float m_base = m_run[r] == -INFINITY ? 0.0f : m_run[r];
      float l = l_run[r];
      rescale[r] = 1.0f;
      if (p.sink != nullptr) {
        // A raw logit that joins the denominator without contributing a value row.
        const float sink = p.sink[h0 + 8 * r];
        const float m_comb = fmaxf(m_base, sink);
        rescale[r] = ptx::ex2((m_base - m_comb) * kLog2e);
        l = fmaf(l, rescale[r], ptx::ex2((sink - m_comb) * kLog2e));
      }
      inv[r] = ptx::div_full(1.0f, l == 0.0f ? 1.0f : l);
    }
    sm.x[lane] = rescale[0];
    sm.x[32 + lane] = rescale[1];
    sm.x[64 + lane] = inv[0];
    sm.x[96 + lane] = inv[1];
    ptx::bar_arrive(bar_logits, 64);
  } else {
    ptx::bar_sync(bar_logits, 64);
    rescale[0] = sm.x[lane];
    rescale[1] = sm.x[32 + lane];
    inv[0] = sm.x[64 + lane];
    inv[1] = sm.x[96 + lane];
  }
  uint16_t* out_row0 = p.out + tok * p.out_stride_t + static_cast<int64_t>(h0) * kDim;
  uint16_t* out_row1 = out_row0 + 8 * kDim;
  store_chunks<kNumChunks>(out_row0, out_row1, acc, kFirstChunk, rescale, inv, t4);
  if constexpr (kUpper) {
#pragma unroll
    for (int mp = 0; mp < 4; ++mp) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int d = kDNope + mp * 16 + half * 8 + static_cast<int>(t4) * 2;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          uint16_t* o = r == 0 ? out_row0 : out_row1;
          const float v0 = (acc_rope[mp][half][2 * r] * rescale[r]) * inv[r];
          const float v1 = (acc_rope[mp][half][2 * r + 1] * rescale[r]) * inv[r];
          *reinterpret_cast<uint32_t*>(o + d) = ptx::cvt_bf16x2(v0, v1);
        }
      }
    }
  }
}

__global__ void __launch_bounds__(kThreads, 1) sparse_mla_verify_sm120_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5, lane = tid & 31;

  Smem sm;
  sm.base = ptx::to_smem(smem);
  sm.scales = smem + kOffScale;
  sm.valid = reinterpret_cast<int32_t*>(smem + kOffValid);
  sm.x = reinterpret_cast<float*>(smem + kOffX) + (warp & 3) * (kXFloats * 32);

  int32_t slot = -1, piece = 0, pieces = 1;
  int64_t tok = blockIdx.x;
  if (p.max_splits > 1) {
    const int4 work = plan_split(p, reinterpret_cast<int32_t*>(smem + kOffX), tid);
    if (work.x < 0) return;
    tok = work.x;
    piece = work.y;
    pieces = work.z;
    if (piece == 0 && tid == 0) p.split_info[tok] = make_int2(pieces, work.w);
    if (pieces > 1) slot = static_cast<int32_t>(blockIdx.x);
  }
  const int2 len = token_lens(p, tok);
  const int32_t len_a = len.x, len_b = len.y;
  const int32_t nt_a = (len_a + kBlockN - 1) / kBlockN;
  const int32_t nt = nt_a + (len_b + kBlockN - 1) / kBlockN;
  const Loader ld{
      p, tok, len_a, len_b, nt_a, nt, tid >> 2, tid & 3, piece * nt / pieces, (piece + 1) * nt / pieces};

  // Lower warps own nope chunks 0-3; upper warps chunks 4-6 plus the rope tail. Warps
  // w and w + 4 form a pair over the same 16 heads and share an SM sub-partition.
  if (warp >= 4) {
    attend<true>(p, sm, ld, warp, lane, slot);
  } else {
    attend<false>(p, sm, ld, warp, lane, slot);
  }
}

// Combines the pieces of split tokens (piece s of token t sits in slot first + s); grid
// (T, 4 head groups), 256 threads, each thread one head and 32 output dims.
__global__ void __launch_bounds__(kThreads) sparse_mla_verify_sm120_merge(const __grid_constant__ Params p) {
  const int64_t tok = blockIdx.x;
  const int2 info = p.split_info[tok];
  if (info.x <= 1) return;
  const uint32_t h = blockIdx.y * 16 + (threadIdx.x >> 4);
  const int d0 = static_cast<int>(threadIdx.x & 15) * 32;
  float m_tot = -INFINITY;
  for (int s = 0; s < info.x; ++s) m_tot = fmaxf(m_tot, p.part_ml[static_cast<int64_t>(info.y + s) * kHeads + h].x);
  float acc[32];
#pragma unroll
  for (int k = 0; k < 32; ++k) acc[k] = 0.0f;
  float l = 0.0f;
  for (int s = 0; s < info.x; ++s) {
    const int64_t slot = info.y + s;
    const float2 ml = p.part_ml[slot * kHeads + h];
    if (ml.x == -INFINITY) continue;
    const float w = ptx::ex2((ml.x - m_tot) * kLog2e);
    l = fmaf(ml.y, w, l);
    const float4* src = reinterpret_cast<const float4*>(p.part_acc + (slot * kHeads + h) * kDim + d0);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float4 v = src[k];
      acc[4 * k] = fmaf(v.x, w, acc[4 * k]);
      acc[4 * k + 1] = fmaf(v.y, w, acc[4 * k + 1]);
      acc[4 * k + 2] = fmaf(v.z, w, acc[4 * k + 2]);
      acc[4 * k + 3] = fmaf(v.w, w, acc[4 * k + 3]);
    }
  }
  const float m_base = m_tot == -INFINITY ? 0.0f : m_tot;
  float rescale = 1.0f;
  if (p.sink != nullptr) {
    const float sink = p.sink[h];
    const float m_comb = fmaxf(m_base, sink);
    rescale = ptx::ex2((m_base - m_comb) * kLog2e);
    l = fmaf(l, rescale, ptx::ex2((sink - m_comb) * kLog2e));
  }
  const float inv = ptx::div_full(1.0f, l == 0.0f ? 1.0f : l);
  uint16_t* o = p.out + tok * p.out_stride_t + static_cast<int64_t>(h) * kDim + d0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    uint2 w;
    w.x = ptx::cvt_bf16x2((acc[4 * k] * rescale) * inv, (acc[4 * k + 1] * rescale) * inv);
    w.y = ptx::cvt_bf16x2((acc[4 * k + 2] * rescale) * inv, (acc[4 * k + 3] * rescale) * inv);
    *reinterpret_cast<uint2*>(o + 4 * k) = w;
  }
}

}  // namespace sparse_mla_sm120

struct SparseMlaVerifySm120 {
  static void
  run(tvm::ffi::TensorView q,
      tvm::ffi::TensorView pool_a,
      tvm::ffi::TensorView idx_a,
      tvm::ffi::TensorView len_a,
      tvm::ffi::TensorView pool_b,
      tvm::ffi::TensorView idx_b,
      tvm::ffi::TensorView len_b,
      tvm::ffi::TensorView sink,
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView part_acc,
      tvm::ffi::TensorView part_ml,
      tvm::ffi::TensorView split_info,
      int64_t max_splits,
      int64_t page_bytes_a,
      int64_t page_bytes_b,
      int64_t log2_page_a,
      int64_t log2_page_b,
      int64_t has_b,
      int64_t has_sink,
      double sm_scale) {
    using namespace host;
    namespace k = sparse_mla_sm120;
    auto T = SymbolicSize{"num_tokens"};
    auto q_stride = SymbolicSize{"q_stride_t"};
    auto out_stride = SymbolicSize{"out_stride_t"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T, k::kHeads, k::kDim})  //
        .with_strides({q_stride, k::kDim, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(q);
    TensorMatcher({T, k::kHeads, k::kDim})  //
        .with_strides({out_stride, k::kDim, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(out);
    auto topk_a = SymbolicSize{"topk_a"};
    TensorMatcher({T, topk_a}).with_dtype<int32_t>().with_device(device).verify(idx_a);
    TensorMatcher({T}).with_dtype<int32_t>().with_device(device).verify(len_a);
    TensorMatcher({-1}).with_dtype<uint8_t>().with_device(device).verify(pool_a);
    int64_t topk_b = 0;
    if (has_b) {
      auto tb = SymbolicSize{"topk_b"};
      TensorMatcher({T, tb}).with_dtype<int32_t>().with_device(device).verify(idx_b);
      TensorMatcher({T}).with_dtype<int32_t>().with_device(device).verify(len_b);
      TensorMatcher({-1}).with_dtype<uint8_t>().with_device(device).verify(pool_b);
      topk_b = tb.unwrap();
    }
    if (has_sink) {
      TensorMatcher({k::kHeads}).with_dtype<float>().with_device(device).verify(sink);
    }
    CHECK_HOST(page_bytes_a % 16 == 0 && (!has_b || page_bytes_b % 16 == 0))
        << "sparse_mla_verify_sm120: page strides must be 16-byte aligned";

    k::Params params{};
    params.q = static_cast<const uint16_t*>(q.data_ptr());
    params.pool_a = static_cast<const uint8_t*>(pool_a.data_ptr());
    params.idx_a = static_cast<const int32_t*>(idx_a.data_ptr());
    params.len_a = static_cast<const int32_t*>(len_a.data_ptr());
    params.pool_b = has_b ? static_cast<const uint8_t*>(pool_b.data_ptr()) : nullptr;
    params.idx_b = has_b ? static_cast<const int32_t*>(idx_b.data_ptr()) : nullptr;
    params.len_b = has_b ? static_cast<const int32_t*>(len_b.data_ptr()) : nullptr;
    params.sink = has_sink ? static_cast<const float*>(sink.data_ptr()) : nullptr;
    params.out = static_cast<uint16_t*>(out.data_ptr());
    params.q_stride_t = q_stride.unwrap();
    params.out_stride_t = out_stride.unwrap();
    params.page_bytes_a = page_bytes_a;
    params.page_bytes_b = page_bytes_b;
    params.topk_a = topk_a.unwrap();
    params.topk_b = topk_b;
    params.foot_a = (int64_t{1} << log2_page_a) * k::kRowBytes;
    params.foot_b = (int64_t{1} << log2_page_b) * k::kRowBytes;
    params.log2_page_a = static_cast<uint32_t>(log2_page_a);
    params.log2_page_b = static_cast<uint32_t>(log2_page_b);
    params.sm_scale = static_cast<float>(sm_scale);

    const DLDevice dev = device.unwrap();
    const auto num_tokens = static_cast<uint32_t>(T.unwrap());
    const auto num_sms = static_cast<int32_t>(runtime::get_sm_count(dev.device_id));
    params.num_tokens = static_cast<int32_t>(num_tokens);
    params.num_sms = num_sms;
    // The plan gives each token one thread and keeps every piece resident at once.
    params.max_splits = (max_splits > 1 && num_tokens <= static_cast<uint32_t>(std::min(num_sms, k::kThreads)))
                            ? static_cast<int32_t>(std::min<int64_t>(max_splits, k::kMaxSplits))
                            : 1;
    if (params.max_splits > 1) {
      TensorMatcher({-1, k::kHeads, k::kDim}).with_dtype<float>().with_device(device).verify(part_acc);
      TensorMatcher({-1, k::kHeads, 2}).with_dtype<float>().with_device(device).verify(part_ml);
      TensorMatcher({-1, 2}).with_dtype<int32_t>().with_device(device).verify(split_info);
      CHECK_HOST(part_acc.size(0) >= num_sms && part_ml.size(0) >= num_sms && split_info.size(0) >= num_tokens)
          << "sparse_mla_verify_sm120: split workspace too small";
      params.part_acc = static_cast<float*>(part_acc.data_ptr());
      params.part_ml = static_cast<float2*>(part_ml.data_ptr());
      params.split_info = static_cast<int2*>(split_info.data_ptr());
    }
    runtime::set_max_dynamic_smem_per_device<k::sparse_mla_verify_sm120_kernel>(dev, k::kSmemBytes);
    if (num_tokens == 0) return;
    // A split plan never has more than num_sms work items.
    const uint32_t grid = params.max_splits > 1
                              ? std::min(num_tokens * static_cast<uint32_t>(params.max_splits), static_cast<uint32_t>(num_sms))
                              : num_tokens;
    LaunchKernel(grid, k::kThreads, dev, k::kSmemBytes)(k::sparse_mla_verify_sm120_kernel, params);
    if (params.max_splits > 1) {
      LaunchKernel(dim3(num_tokens, k::kHeads / 16), k::kThreads, dev)(k::sparse_mla_verify_sm120_merge, params);
    }
  }
};

}  // namespace sglang
