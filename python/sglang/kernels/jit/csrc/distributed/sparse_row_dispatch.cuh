// SPDX-License-Identifier: Apache-2.0
// Sparse-row FP8 push dispatch for the attention-DP x EP8 MoE: the all-gather side of
// sparse_row_rs.cuh's island combine, shipping a row only to the ranks that own one of its experts.
//
// Contract (8 ranks, rows of exactly 5120 bf16, 0 < m <= max_rows, 0 < top_k <= 7):
//   x        [m, 5120] bf16, this rank's MoE input rows.
//   ids      [m, top_k] int32 global expert ids routed at the source, weights [m, top_k] fp32.
//            Expert e lives on rank e / experts_per_rank.
//   real     optional device int64[8]: rank d's rows >= real[d] are DP pad rows (never sent).
//   out      [8m, 5120] bf16: row s * m + r is rank s's row r wherever this rank owns one of its
//            experts; every other row is zero, so no stale bytes reach the MoE.
//   out_ids  [8m, top_k] int32 local expert ids (-1 for experts held elsewhere and for rows not
//            delivered), out_w [8m, top_k] fp32 (0 for rows not delivered).
// Numerics: a remote row is quantized once exactly like sgl_per_token_quant_fp8 (scale = amax /
//   448, e4m3 RN satfinite) and written as bf16(q * scale), the values b12x's flat all-gather
//   writes; own rows are copied unquantized. The *_nvfp4 kernels (end of the device section) run
//   the same protocol with a 4-bit payload and deliver humming's MXFP8 w13 operand instead.
//
// Receive region per rank (cudaIpc-shared, zeroed), slot = source rank (the own slot is unused):
//   payload [8][max_rows][5120] e4m3, meta [8][max_rows][16] u32, tag [8][max_rows] u32.
//   meta: global ids in words [0, 7), the owner mask (bit d: rank d owns an expert) in word 7,
//   fp32 weights in words [8, 15). tag 0 = empty, 0xFFFFFFFF = absent, else the scale bits.
// Schedule (b12x's 2x4 islands: ranks 0-3 and 4-7, pair r ^ 4):
// * push: one CTA per own row quantizes it once and writes it to every island peer that owns
//   one of its experts and, if an owner is in the other island, once to the pair (the proxy);
//   the remaining island peers and the pair get an absent tag. Pad rows are absent everywhere.
// * proxy: one CTA per pair row waits for the cross tag and forwards the bytes unchanged to the
//   island peers in the owner mask (absent to the others); the cross tag stays for receive.
// * receive: one CTA per gathered row; own rows come from x, the others wait for their tag
//   (written by an island peer's push, the pair's push or an island peer's proxy), are
//   dequantized where this rank owns an expert, and the tag is reset.
// Every call writes and consumes every tag of rows < m, so all tags read empty between calls.
// Waits depend only on peers' push and proxy kernels, so they cannot form a cycle. One buffer is
// safe because callers separate two dispatches with a collective every rank must enter (the MoE
// combine): a rank starts its next push only after every peer has finished its receive.
// A wait never traps: after timeout_ns it ORs a bit into *err (printing once), treats the row
// as absent and returns; the caller checks *err.
//
// The device section compiles standalone (define SGL_SPARSE_ROW_DISPATCH_DEVICE_ONLY) so the
// protocol can be tested without tvm-ffi.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace sglang::sparse_row_dispatch {

constexpr int kWorld = 8;
constexpr int kIsland = 4;
constexpr int kRowElems = 5120;
constexpr int kElemsPerThread = 16;                    // 2 x 16 B of bf16 in, 16 B of e4m3 out
constexpr int kThreads = kRowElems / kElemsPerThread;  // 320
constexpr int kWarps = kThreads / 32;
constexpr int kMaxTopK = 7;
constexpr int kMetaWords = 16;
constexpr int kMaskWord = kMaxTopK;
constexpr int kWeightWord = 8;
constexpr int kPushDests = kIsland;  // 3 island peers + the pair
constexpr uint32_t kTagEmpty = 0u;
constexpr uint32_t kTagAbsent = 0xFFFFFFFFu;
// A present all-zero row: its payload is zero, so any scale dequantizes it to exact zeros.
constexpr uint32_t kTagZeroRow = 1u;
constexpr float kFp8Max = 448.0f;
// Bits of the error word, one per waiting kernel.
constexpr uint32_t kErrProxy = 1u;
constexpr uint32_t kErrReceive = 2u;

static_assert(kWeightWord + kMaxTopK <= kMetaWords && kMaskWord < kWeightWord, "meta layout");
static_assert(kMetaWords <= kThreads, "one thread per meta word");

__host__ __device__ inline size_t payload_bytes(uint32_t max_rows) {
  return static_cast<size_t>(kWorld) * max_rows * kRowElems;
}

__host__ __device__ inline size_t meta_bytes(uint32_t max_rows) {
  return static_cast<size_t>(kWorld) * max_rows * kMetaWords * sizeof(uint32_t);
}

__host__ __device__ inline size_t region_bytes(uint32_t max_rows) {
  return payload_bytes(max_rows) + meta_bytes(max_rows) + static_cast<size_t>(kWorld) * max_rows * sizeof(uint32_t);
}

__device__ __forceinline__ uint8_t* slot_row(uint8_t* region, uint32_t src, uint32_t r, uint32_t max_rows) {
  return region + (static_cast<size_t>(src) * max_rows + r) * kRowElems;
}

__device__ __forceinline__ uint32_t* slot_meta(uint8_t* region, uint32_t src, uint32_t r, uint32_t max_rows) {
  return reinterpret_cast<uint32_t*>(region + payload_bytes(max_rows)) +
         (static_cast<size_t>(src) * max_rows + r) * kMetaWords;
}

__device__ __forceinline__ uint32_t* slot_tag(uint8_t* region, uint32_t src, uint32_t r, uint32_t max_rows) {
  return reinterpret_cast<uint32_t*>(region + payload_bytes(max_rows) + meta_bytes(max_rows)) +
         static_cast<size_t>(src) * max_rows + r;
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void st_relaxed_sys_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_relaxed_sys_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ uint4 ld_relaxed_sys_v4(const void* ptr) {
  uint4 v;
  asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_global_v4(void* ptr, const uint4& v) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void st_global_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.global.u32 [%0], %1;" ::"l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ unsigned long long globaltimer_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

/// Push destination j of `rank`: island peers for j < 3, the pair for j == 3.
__device__ __forceinline__ uint32_t push_dest(uint32_t rank, uint32_t j) {
  const uint32_t me = rank & (kIsland - 1);
  return j < kIsland - 1 ? (rank & kIsland) | ((me + 1 + j) & (kIsland - 1)) : rank ^ kIsland;
}

/// Source of receive block row-group j: the own rank first (no wait), then the island peers
/// (direct), the pair (cross) and the other island's remaining ranks (forwarded by a proxy).
__device__ __forceinline__ uint32_t receive_source(uint32_t rank, uint32_t j) {
  const uint32_t me = rank & (kIsland - 1);
  if (j == 0) return rank;
  if (j < kIsland) return (rank & kIsland) | ((me + j) & (kIsland - 1));
  if (j == kIsland) return rank ^ kIsland;
  return ((rank & kIsland) ^ kIsland) | ((me + j - kIsland) & (kIsland - 1));
}

__device__ __forceinline__ bool row_is_real(const int64_t* real_rows, uint32_t rank, uint32_t r) {
  return real_rows == nullptr || static_cast<int64_t>(r) < real_rows[rank];
}

__device__ __forceinline__ int32_t local_expert(int32_t e, uint32_t rank, uint32_t experts_per_rank) {
  const int32_t lo = static_cast<int32_t>(rank * experts_per_rank);
  return e >= lo && e < lo + static_cast<int32_t>(experts_per_rank) ? e - lo : -1;
}

/// Wait for one tag without consuming it. On timeout set `err_bit` in *err and return absent.
__device__ __forceinline__ uint32_t wait_tag(
    const uint32_t* tag, unsigned long long timeout_ns, uint32_t* err, uint32_t err_bit, uint32_t rank, uint32_t src,
    uint32_t r) {
  uint32_t v = ld_relaxed_sys_u32(tag);
  if (v == kTagEmpty) {
    const unsigned long long start = globaltimer_ns();
    uint32_t backoff = 64;
    do {
      __nanosleep(backoff);
      backoff = backoff < 512 ? backoff * 2 : 512;
      v = ld_relaxed_sys_u32(tag);
      if (v == kTagEmpty && globaltimer_ns() - start > timeout_ns) {
        if (atomicOr(err, err_bit) == 0u) {
          printf(
              "[sparse_row_dispatch] rank %u: source %u row %u still empty after %llu ns (error bit %u); "
              "a peer stopped or the protocol broke\n",
              rank, src, r, timeout_ns, err_bit);
        }
        return kTagAbsent;
      }
    } while (v == kTagEmpty);
  }
  // Acquire side of the writer's release; the payload loads follow it via a CTA barrier.
  return ld_acquire_sys_u32(tag);
}

/// One CTA per own row r: quantize once, write payload + meta to the destinations that need the
/// row, then release a present tag to them and an absent tag to the other destinations.
__global__ void __launch_bounds__(kThreads) push_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ ids,
    const float* __restrict__ weights,
    const int64_t* __restrict__ real_rows,
    const int64_t* __restrict__ bases,
    uint32_t rank,
    uint32_t max_rows,
    uint32_t top_k,
    uint32_t experts_per_rank) {
  __shared__ float s_warp_max[kWarps];
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;

  uint32_t owners = 0;
  if (row_is_real(real_rows, rank, r)) {
    for (uint32_t k = 0; k < top_k; ++k) {
      const int32_t e = ids[r * top_k + k];
      if (e >= 0 && e < static_cast<int32_t>(kWorld * experts_per_rank)) owners |= 1u << (e / experts_per_rank);
    }
  }
  const uint32_t other_island = (rank & kIsland) ? 0x0Fu : 0xF0u;
  uint32_t need = (owners & other_island) ? 1u << (kPushDests - 1) : 0u;
#pragma unroll
  for (uint32_t j = 0; j < kPushDests - 1; ++j) {
    need |= ((owners >> push_dest(rank, j)) & 1u) << j;
  }
  if (need == 0) {
    if (t < kPushDests) {
      uint8_t* region = reinterpret_cast<uint8_t*>(bases[push_dest(rank, t)]);
      st_relaxed_sys_u32(slot_tag(region, rank, r, max_rows), kTagAbsent);
    }
    return;
  }

  float v[kElemsPerThread];
  {
    const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * kRowElems) + 2 * t;
    const uint4 raw[2] = {src[0], src[1]};
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(raw);
#pragma unroll
    for (int i = 0; i < kElemsPerThread / 2; ++i) {
      const float2 f = __bfloat1622float2(h[i]);
      v[2 * i] = f.x;
      v[2 * i + 1] = f.y;
    }
  }
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < kElemsPerThread; ++i) {
    amax = fmaxf(amax, fabsf(v[i]));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  }
  if ((t & 31) == 0) s_warp_max[t >> 5] = amax;
  __syncthreads();
  amax = s_warp_max[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w) {
    amax = fmaxf(amax, s_warp_max[w]);
  }

  // sgl_per_token_quant_fp8 arithmetic, element for element.
  const float scale = amax / kFp8Max;
  const float scale_inv = 1.0f / scale;
  uint4 q = make_uint4(0u, 0u, 0u, 0u);
  uint32_t tag = kTagZeroRow;
  // 1 / scale is inf only for rows far below bf16 resolution of any MoE input; they go as zeros.
  if (amax != 0.0f && !isinf(scale_inv)) {
    uint8_t* qb = reinterpret_cast<uint8_t*>(&q);
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
      const float f = fmaxf(fminf(v[i] * scale_inv, kFp8Max), -kFp8Max);
      qb[i] = static_cast<__nv_fp8_e4m3>(f).__x;
    }
    tag = __float_as_uint(scale);
  }
  uint32_t meta = 0;
  if (t < top_k) {
    meta = static_cast<uint32_t>(ids[r * top_k + t]);
  } else if (t == kMaskWord) {
    meta = owners;
  } else if (t >= kWeightWord && t < kWeightWord + top_k) {
    meta = __float_as_uint(weights[r * top_k + (t - kWeightWord)]);
  }
  // Rotate the destination order per row so consecutive CTAs start on different links.
#pragma unroll
  for (uint32_t i = 0; i < kPushDests; ++i) {
    const uint32_t j = (i + r) % kPushDests;
    if ((need >> j) & 1u) {
      uint8_t* region = reinterpret_cast<uint8_t*>(bases[push_dest(rank, j)]);
      st_global_v4(slot_row(region, rank, r, max_rows) + static_cast<size_t>(t) * kElemsPerThread, q);
      if (t < kMetaWords) st_global_u32(slot_meta(region, rank, r, max_rows) + t, meta);
    }
  }
  // Every thread's stores precede the barrier; each releasing thread then orders all of them
  // before its tag at system scope.
  __syncthreads();
  if (t < kPushDests) {
    uint8_t* region = reinterpret_cast<uint8_t*>(bases[push_dest(rank, t)]);
    uint32_t* dst_tag = slot_tag(region, rank, r, max_rows);
    if ((need >> t) & 1u) {
      st_release_sys_u32(dst_tag, tag);
    } else {
      st_relaxed_sys_u32(dst_tag, kTagAbsent);
    }
  }
}

/// One CTA per pair row r: forward the pair's row from the own cross slot to the island peers
/// that own one of its experts. The cross tag is left for the receive kernel.
__global__ void __launch_bounds__(kThreads) proxy_kernel(
    const int64_t* __restrict__ bases,
    int64_t local_base,
    uint32_t rank,
    uint32_t max_rows,
    unsigned long long timeout_ns,
    uint32_t* err) {
  __shared__ uint32_t s_tag;
  __shared__ uint32_t s_owners;
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t src = rank ^ kIsland;
  uint8_t* region = reinterpret_cast<uint8_t*>(local_base);
  if (t == 0) {
    const uint32_t tag = wait_tag(slot_tag(region, src, r, max_rows), timeout_ns, err, kErrProxy, rank, src, r);
    s_tag = tag;
    s_owners = tag == kTagAbsent ? 0u : ld_relaxed_sys_u32(slot_meta(region, src, r, max_rows) + kMaskWord);
  }
  __syncthreads();
  const uint32_t tag = s_tag;
  const uint32_t owners = s_owners;
  uint32_t need = 0;
#pragma unroll
  for (uint32_t j = 0; j < kIsland - 1; ++j) {
    need |= ((owners >> push_dest(rank, j)) & 1u) << j;
  }
  if (need != 0) {
    const uint4 q = ld_relaxed_sys_v4(slot_row(region, src, r, max_rows) + static_cast<size_t>(t) * kElemsPerThread);
    const uint32_t meta = t < kMetaWords ? ld_relaxed_sys_u32(slot_meta(region, src, r, max_rows) + t) : 0u;
#pragma unroll
    for (uint32_t i = 0; i < kIsland - 1; ++i) {
      const uint32_t j = (i + r) % (kIsland - 1);
      if ((need >> j) & 1u) {
        uint8_t* peer = reinterpret_cast<uint8_t*>(bases[push_dest(rank, j)]);
        st_global_v4(slot_row(peer, src, r, max_rows) + static_cast<size_t>(t) * kElemsPerThread, q);
        if (t < kMetaWords) st_global_u32(slot_meta(peer, src, r, max_rows) + t, meta);
      }
    }
    __syncthreads();
  }
  if (t < kIsland - 1) {
    uint8_t* peer = reinterpret_cast<uint8_t*>(bases[push_dest(rank, t)]);
    uint32_t* dst_tag = slot_tag(peer, src, r, max_rows);
    if ((need >> t) & 1u) {
      st_release_sys_u32(dst_tag, tag);
    } else {
      st_relaxed_sys_u32(dst_tag, kTagAbsent);
    }
  }
}

__device__ __forceinline__ void zero_row(__nv_bfloat16* out, size_t row, uint32_t t) {
  uint4* dst = reinterpret_cast<uint4*>(out + row * kRowElems) + 2 * t;
  dst[0] = make_uint4(0u, 0u, 0u, 0u);
  dst[1] = make_uint4(0u, 0u, 0u, 0u);
}

/// One CTA per gathered row: blockIdx.x = j * m + r with source receive_source(rank, j).
__global__ void __launch_bounds__(kThreads) receive_kernel(
    __nv_bfloat16* __restrict__ out,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_w,
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ ids,
    const float* __restrict__ weights,
    const int64_t* __restrict__ real_rows,
    int64_t local_base,
    uint32_t m,
    uint32_t rank,
    uint32_t max_rows,
    uint32_t top_k,
    uint32_t experts_per_rank,
    unsigned long long timeout_ns,
    uint32_t* err) {
  __shared__ uint32_t s_tag;
  __shared__ uint32_t s_meta[kMetaWords];
  const uint32_t j = blockIdx.x / m;
  const uint32_t r = blockIdx.x - j * m;
  const uint32_t t = threadIdx.x;
  const uint32_t src = receive_source(rank, j);
  const size_t row = static_cast<size_t>(src) * m + r;

  if (src == rank) {
    const bool real = row_is_real(real_rows, rank, r);
    if (t < top_k) {
      out_ids[row * top_k + t] = real ? local_expert(ids[r * top_k + t], rank, experts_per_rank) : -1;
      out_w[row * top_k + t] = real ? weights[r * top_k + t] : 0.0f;
    }
    if (real) {
      const uint4* in = reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * kRowElems) + 2 * t;
      uint4* dst = reinterpret_cast<uint4*>(out + row * kRowElems) + 2 * t;
      dst[0] = in[0];
      dst[1] = in[1];
    } else {
      zero_row(out, row, t);
    }
    return;
  }

  uint8_t* region = reinterpret_cast<uint8_t*>(local_base);
  if (t == 0) {
    uint32_t* tag = slot_tag(region, src, r, max_rows);
    s_tag = wait_tag(tag, timeout_ns, err, kErrReceive, rank, src, r);
    // Consumed: the slot belongs to the next dispatch, which no writer can start before this
    // kernel has finished (see the protocol note above).
    st_relaxed_sys_u32(tag, kTagEmpty);
  }
  __syncthreads();
  const uint32_t tag = s_tag;
  if (tag == kTagAbsent) {
    if (t < top_k) {
      out_ids[row * top_k + t] = -1;
      out_w[row * top_k + t] = 0.0f;
    }
    zero_row(out, row, t);
    return;
  }
  if (t < kMetaWords) s_meta[t] = ld_relaxed_sys_u32(slot_meta(region, src, r, max_rows) + t);
  __syncthreads();
  const bool owner = (s_meta[kMaskWord] >> rank) & 1u;
  if (t < top_k) {
    out_ids[row * top_k + t] = owner ? local_expert(static_cast<int32_t>(s_meta[t]), rank, experts_per_rank) : -1;
    out_w[row * top_k + t] = owner ? __uint_as_float(s_meta[kWeightWord + t]) : 0.0f;
  }
  if (!owner) {
    zero_row(out, row, t);
    return;
  }
  const float scale = __uint_as_float(tag);
  const uint4 q = ld_relaxed_sys_v4(slot_row(region, src, r, max_rows) + static_cast<size_t>(t) * kElemsPerThread);
  const uint8_t* qb = reinterpret_cast<const uint8_t*>(&q);
  uint4 packed[2];
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(packed);
#pragma unroll
  for (int i = 0; i < kElemsPerThread / 2; ++i) {
    __nv_fp8_e4m3 lo, hi;
    lo.__x = qb[2 * i];
    hi.__x = qb[2 * i + 1];
    // fp32 product rounded once to bf16, as b12x's all-gather writes its output.
    h[i] = __floats2bfloat162_rn(static_cast<float>(lo) * scale, static_cast<float>(hi) * scale);
  }
  uint4* dst = reinterpret_cast<uint4*>(out + row * kRowElems) + 2 * t;
  dst[0] = packed[0];
  dst[1] = packed[1];
}

// ---- NVFP4 payload, delivered as the MXFP8 w13 operand of humming's INDEXED MoE ----
// Same regions, tags, meta and schedule; a remote row uses the first 2880 B of its slot:
// e2m1 values (element 2i in the low nibble of byte i) in [0, 2560), one e4m3 scale per 16
// elements in [2560, 2880), and the tag is the fp32 row scale amax / (6 * 448), so an element is
// e2m1 * e4m3 scale * row scale. The receive writes humming's dynamic-group MXFP8 operand: e4m3
// values and one e8m0 scale per 32 elements, four per u32 (low byte first), quantized as
// humming's process_input does; own rows are quantized from x. Rows not delivered are left
// unwritten: their ids are all -1, so the INDEXED GEMM never reads them.
constexpr int kFp4ValueBytes = kRowElems / 2;
constexpr int kFp4ScaleBytes = kRowElems / kElemsPerThread;
constexpr int kFp4PayloadBytes = kFp4ValueBytes + kFp4ScaleBytes;
constexpr int kFp4PayloadVecs = kFp4PayloadBytes / 16;
constexpr float kFp4Max = 6.0f;
// Below this a row goes as exact zeros; its e4m3 block scales would underflow anyway.
constexpr float kFp4MinAmax = 1e-30f;
constexpr int kMxGroupElems = 32;
constexpr int kMxScaleWords = kRowElems / kMxGroupElems / 4;
// humming's process_input floor for a group's scale (quantization.cuh, quant_group).
constexpr float kMxMinScale = 1e-30f;

static_assert(kFp4PayloadBytes % 16 == 0 && kFp4PayloadBytes <= kRowElems, "fp4 slot layout");
static_assert(kFp4PayloadVecs <= kThreads, "one thread per forwarded vector");
static_assert(kMxGroupElems == 2 * kElemsPerThread, "an MX group is an even/odd lane pair");

__device__ __forceinline__ float e4m3_value(uint32_t byte) {
  __nv_fp8_e4m3 v;
  v.__x = static_cast<__nv_fp8_storage_t>(byte);
  return static_cast<float>(v);
}

/// The smallest e4m3 value >= value (value >= 0), capped at 448, so no element of the block clips.
__device__ __forceinline__ uint32_t e4m3_round_up(float value) {
  const __nv_fp8_e4m3 rounded(value);
  uint32_t byte = rounded.__x;
  if (static_cast<float>(rounded) < value && byte < 0x7Eu) ++byte;
  return byte;
}

/// e2m1 code of x: round to nearest even, saturating at 6 (cvt.rn.satfinite.e2m1x2 semantics).
__device__ __forceinline__ uint32_t e2m1_code(float x) {
  const float a = fabsf(x);
  const uint32_t mag = static_cast<uint32_t>(a > 0.25f) + static_cast<uint32_t>(a >= 0.75f) +
                       static_cast<uint32_t>(a > 1.25f) + static_cast<uint32_t>(a >= 1.75f) +
                       static_cast<uint32_t>(a > 2.5f) + static_cast<uint32_t>(a >= 3.5f) +
                       static_cast<uint32_t>(a > 5.0f);
  return mag | (x < 0.0f ? 8u : 0u);
}

__device__ __forceinline__ float e2m1_value(uint32_t code) {
  const uint32_t mag = code & 7u;
  const float a = mag < 4u ? 0.5f * static_cast<float>(mag)
                           : (mag < 6u ? static_cast<float>(mag - 2u) : 2.0f * static_cast<float>(mag - 4u));
  return (code & 8u) ? -a : a;
}

__device__ __forceinline__ void st_global_v2(void* ptr, const uint2& v) {
  asm volatile("st.global.v2.b32 [%0], {%1, %2};" ::"l"(ptr), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ void st_global_u8(void* ptr, uint32_t v) {
  asm volatile("st.global.u8 [%0], %1;" ::"l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ uint2 ld_relaxed_sys_v2(const void* ptr) {
  uint2 v;
  asm volatile("ld.relaxed.sys.global.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t ld_relaxed_sys_u8(const void* ptr) {
  uint32_t v;
  asm volatile("ld.relaxed.sys.global.u8 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void load_row_block(
    const __nv_bfloat16* __restrict__ x, uint32_t r, uint32_t t, float (&v)[kElemsPerThread]) {
  const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * kRowElems) + 2 * t;
  const uint4 raw[2] = {src[0], src[1]};
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(raw);
#pragma unroll
  for (int i = 0; i < kElemsPerThread / 2; ++i) {
    const float2 f = __bfloat1622float2(h[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}

/// MXFP8-quantize the calling lane's 16 elements of `row` (an MX group is the lane pair 2g, 2g+1)
/// exactly as humming's dynamic-group e4m3 / e8m0 process_input; every lane of the CTA must call.
__device__ __forceinline__ void store_mxfp8_block(
    uint8_t* __restrict__ out_q,
    uint32_t* __restrict__ out_scale,
    size_t row,
    uint32_t t,
    const float (&v)[kElemsPerThread]) {
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < kElemsPerThread; ++i) {
    amax = fmaxf(amax, fabsf(v[i]));
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  // e8m0 rounds the scale up to a power of two: the group max lands in (224, 448].
  const float raw = fmaxf(amax / kFp8Max, kMxMinScale);
  const uint32_t scale_bits = (__float_as_uint(raw) + 0x007FFFFFu) & 0x7F800000u;
  const float multiplier = 1.0f / __uint_as_float(scale_bits);
  uint32_t packed[kElemsPerThread / 4];
#pragma unroll
  for (int i = 0; i < kElemsPerThread; i += 4) {
    uint32_t word;
    asm("{ .reg .b16 p0, p1;"
        "cvt.rn.satfinite.e4m3x2.f32 p0, %2, %1;"
        "cvt.rn.satfinite.e4m3x2.f32 p1, %4, %3;"
        "mov.b32 %0, {p0, p1}; }"
        : "=r"(word)
        : "f"(v[i] * multiplier), "f"(v[i + 1] * multiplier), "f"(v[i + 2] * multiplier), "f"(v[i + 3] * multiplier));
    packed[i / 4] = word;
  }
  st_global_v4(
      out_q + row * kRowElems + static_cast<size_t>(t) * kElemsPerThread,
      make_uint4(packed[0], packed[1], packed[2], packed[3]));
  // Scale word w holds groups 4w..4w+3, the groups of lanes 8w, 8w + 2, 8w + 4 and 8w + 6.
  const uint32_t e8m0 = scale_bits >> 23;
  const uint32_t base = (t & 31u) & ~7u;
  const uint32_t b0 = __shfl_sync(0xffffffffu, e8m0, base);
  const uint32_t b1 = __shfl_sync(0xffffffffu, e8m0, base + 2);
  const uint32_t b2 = __shfl_sync(0xffffffffu, e8m0, base + 4);
  const uint32_t b3 = __shfl_sync(0xffffffffu, e8m0, base + 6);
  if ((t & 7u) == 0) {
    st_global_u32(out_scale + row * kMxScaleWords + t / 8, b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
  }
}

/// push_kernel with the NVFP4 payload: one CTA per own row r, lane t quantizes elements
/// [16t, 16t + 16) as one block.
__global__ void __launch_bounds__(kThreads) push_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ ids,
    const float* __restrict__ weights,
    const int64_t* __restrict__ real_rows,
    const int64_t* __restrict__ bases,
    uint32_t rank,
    uint32_t max_rows,
    uint32_t top_k,
    uint32_t experts_per_rank) {
  __shared__ float s_warp_max[kWarps];
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;

  uint32_t owners = 0;
  if (row_is_real(real_rows, rank, r)) {
    for (uint32_t k = 0; k < top_k; ++k) {
      const int32_t e = ids[r * top_k + k];
      if (e >= 0 && e < static_cast<int32_t>(kWorld * experts_per_rank)) owners |= 1u << (e / experts_per_rank);
    }
  }
  const uint32_t other_island = (rank & kIsland) ? 0x0Fu : 0xF0u;
  uint32_t need = (owners & other_island) ? 1u << (kPushDests - 1) : 0u;
#pragma unroll
  for (uint32_t j = 0; j < kPushDests - 1; ++j) {
    need |= ((owners >> push_dest(rank, j)) & 1u) << j;
  }
  if (need == 0) {
    if (t < kPushDests) {
      uint8_t* region = reinterpret_cast<uint8_t*>(bases[push_dest(rank, t)]);
      st_relaxed_sys_u32(slot_tag(region, rank, r, max_rows), kTagAbsent);
    }
    return;
  }

  float v[kElemsPerThread];
  load_row_block(x, r, t, v);
  float block_amax = 0.0f;
#pragma unroll
  for (int i = 0; i < kElemsPerThread; ++i) {
    block_amax = fmaxf(block_amax, fabsf(v[i]));
  }
  float amax = block_amax;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  }
  if ((t & 31) == 0) s_warp_max[t >> 5] = amax;
  __syncthreads();
  amax = s_warp_max[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w) {
    amax = fmaxf(amax, s_warp_max[w]);
  }

  uint2 q = make_uint2(0u, 0u);
  uint32_t block_scale_byte = 0;
  uint32_t tag = kTagZeroRow;
  // Also false for a NaN row, which then goes as zeros.
  if (amax >= kFp4MinAmax) {
    const float row_scale = amax / (kFp4Max * kFp8Max);
    block_scale_byte = e4m3_round_up(block_amax / (kFp4Max * row_scale));
    const float block_scale = e4m3_value(block_scale_byte) * row_scale;
    const float inv = block_scale > 0.0f ? 1.0f / block_scale : 0.0f;
    uint32_t nibbles[2] = {0u, 0u};
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
      nibbles[i / 8] |= e2m1_code(v[i] * inv) << (4 * (i % 8));
    }
    q = make_uint2(nibbles[0], nibbles[1]);
    tag = __float_as_uint(row_scale);
  }
  uint32_t meta = 0;
  if (t < top_k) {
    meta = static_cast<uint32_t>(ids[r * top_k + t]);
  } else if (t == kMaskWord) {
    meta = owners;
  } else if (t >= kWeightWord && t < kWeightWord + top_k) {
    meta = __float_as_uint(weights[r * top_k + (t - kWeightWord)]);
  }
#pragma unroll
  for (uint32_t i = 0; i < kPushDests; ++i) {
    const uint32_t j = (i + r) % kPushDests;
    if ((need >> j) & 1u) {
      uint8_t* slot = slot_row(reinterpret_cast<uint8_t*>(bases[push_dest(rank, j)]), rank, r, max_rows);
      st_global_v2(slot + static_cast<size_t>(t) * (kElemsPerThread / 2), q);
      st_global_u8(slot + kFp4ValueBytes + t, block_scale_byte);
      if (t < kMetaWords) {
        st_global_u32(slot_meta(reinterpret_cast<uint8_t*>(bases[push_dest(rank, j)]), rank, r, max_rows) + t, meta);
      }
    }
  }
  __syncthreads();
  if (t < kPushDests) {
    uint8_t* region = reinterpret_cast<uint8_t*>(bases[push_dest(rank, t)]);
    uint32_t* dst_tag = slot_tag(region, rank, r, max_rows);
    if ((need >> t) & 1u) {
      st_release_sys_u32(dst_tag, tag);
    } else {
      st_relaxed_sys_u32(dst_tag, kTagAbsent);
    }
  }
}

/// proxy_kernel for the NVFP4 payload: forwards the first 2880 B of the pair row's slot.
__global__ void __launch_bounds__(kThreads) proxy_nvfp4_kernel(
    const int64_t* __restrict__ bases,
    int64_t local_base,
    uint32_t rank,
    uint32_t max_rows,
    unsigned long long timeout_ns,
    uint32_t* err) {
  __shared__ uint32_t s_tag;
  __shared__ uint32_t s_owners;
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t src = rank ^ kIsland;
  uint8_t* region = reinterpret_cast<uint8_t*>(local_base);
  if (t == 0) {
    const uint32_t tag = wait_tag(slot_tag(region, src, r, max_rows), timeout_ns, err, kErrProxy, rank, src, r);
    s_tag = tag;
    s_owners = tag == kTagAbsent ? 0u : ld_relaxed_sys_u32(slot_meta(region, src, r, max_rows) + kMaskWord);
  }
  __syncthreads();
  const uint32_t tag = s_tag;
  const uint32_t owners = s_owners;
  uint32_t need = 0;
#pragma unroll
  for (uint32_t j = 0; j < kIsland - 1; ++j) {
    need |= ((owners >> push_dest(rank, j)) & 1u) << j;
  }
  if (need != 0) {
    const bool copies = t < kFp4PayloadVecs;
    const uint4 q = copies ? ld_relaxed_sys_v4(slot_row(region, src, r, max_rows) + static_cast<size_t>(t) * 16)
                           : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t meta = t < kMetaWords ? ld_relaxed_sys_u32(slot_meta(region, src, r, max_rows) + t) : 0u;
#pragma unroll
    for (uint32_t i = 0; i < kIsland - 1; ++i) {
      const uint32_t j = (i + r) % (kIsland - 1);
      if ((need >> j) & 1u) {
        uint8_t* peer = reinterpret_cast<uint8_t*>(bases[push_dest(rank, j)]);
        if (copies) st_global_v4(slot_row(peer, src, r, max_rows) + static_cast<size_t>(t) * 16, q);
        if (t < kMetaWords) st_global_u32(slot_meta(peer, src, r, max_rows) + t, meta);
      }
    }
    __syncthreads();
  }
  if (t < kIsland - 1) {
    uint8_t* peer = reinterpret_cast<uint8_t*>(bases[push_dest(rank, t)]);
    uint32_t* dst_tag = slot_tag(peer, src, r, max_rows);
    if ((need >> t) & 1u) {
      st_release_sys_u32(dst_tag, tag);
    } else {
      st_relaxed_sys_u32(dst_tag, kTagAbsent);
    }
  }
}

/// receive_kernel for the NVFP4 payload into the MXFP8 operand: out_q [8m, 5120] e4m3 and
/// out_scale [8m, 40] u32; blockIdx.x = j * m + r with source receive_source(rank, j).
__global__ void __launch_bounds__(kThreads) receive_nvfp4_kernel(
    uint8_t* __restrict__ out_q,
    uint32_t* __restrict__ out_scale,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_w,
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ ids,
    const float* __restrict__ weights,
    const int64_t* __restrict__ real_rows,
    int64_t local_base,
    uint32_t m,
    uint32_t rank,
    uint32_t max_rows,
    uint32_t top_k,
    uint32_t experts_per_rank,
    unsigned long long timeout_ns,
    uint32_t* err) {
  __shared__ uint32_t s_tag;
  __shared__ uint32_t s_meta[kMetaWords];
  const uint32_t j = blockIdx.x / m;
  const uint32_t r = blockIdx.x - j * m;
  const uint32_t t = threadIdx.x;
  const uint32_t src = receive_source(rank, j);
  const size_t row = static_cast<size_t>(src) * m + r;
  float v[kElemsPerThread];

  if (src == rank) {
    const bool real = row_is_real(real_rows, rank, r);
    if (t < top_k) {
      out_ids[row * top_k + t] = real ? local_expert(ids[r * top_k + t], rank, experts_per_rank) : -1;
      out_w[row * top_k + t] = real ? weights[r * top_k + t] : 0.0f;
    }
    if (!real) return;
    load_row_block(x, r, t, v);
    store_mxfp8_block(out_q, out_scale, row, t, v);
    return;
  }

  uint8_t* region = reinterpret_cast<uint8_t*>(local_base);
  if (t == 0) {
    uint32_t* tag = slot_tag(region, src, r, max_rows);
    s_tag = wait_tag(tag, timeout_ns, err, kErrReceive, rank, src, r);
    // Consumed, as in receive_kernel.
    st_relaxed_sys_u32(tag, kTagEmpty);
  }
  __syncthreads();
  const uint32_t tag = s_tag;
  if (tag == kTagAbsent) {
    if (t < top_k) {
      out_ids[row * top_k + t] = -1;
      out_w[row * top_k + t] = 0.0f;
    }
    return;
  }
  if (t < kMetaWords) s_meta[t] = ld_relaxed_sys_u32(slot_meta(region, src, r, max_rows) + t);
  __syncthreads();
  const bool owner = (s_meta[kMaskWord] >> rank) & 1u;
  if (t < top_k) {
    out_ids[row * top_k + t] = owner ? local_expert(static_cast<int32_t>(s_meta[t]), rank, experts_per_rank) : -1;
    out_w[row * top_k + t] = owner ? __uint_as_float(s_meta[kWeightWord + t]) : 0.0f;
  }
  if (!owner) return;
  if (tag == kTagZeroRow) {
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
      v[i] = 0.0f;
    }
  } else {
    const uint8_t* slot = slot_row(region, src, r, max_rows);
    const uint2 q = ld_relaxed_sys_v2(slot + static_cast<size_t>(t) * (kElemsPerThread / 2));
    const float block_scale = e4m3_value(ld_relaxed_sys_u8(slot + kFp4ValueBytes + t)) * __uint_as_float(tag);
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
      const uint32_t word = i < 8 ? q.x : q.y;
      v[i] = e2m1_value((word >> (4 * (i % 8))) & 0xFu) * block_scale;
    }
  }
  store_mxfp8_block(out_q, out_scale, row, t, v);
}

}  // namespace sglang::sparse_row_dispatch

#ifndef SGL_SPARSE_ROW_DISPATCH_DEVICE_ONLY

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

namespace sglang::sparse_row_dispatch {

/// \brief Verify the source rows and their routing; return m.
inline int64_t verified_source(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView weights,
    host::SymbolicDevice& device,
    int64_t rank,
    int64_t max_rows,
    int64_t experts_per_rank,
    int64_t& top_k) {
  using namespace host;
  auto rows = SymbolicSize{"rows"};
  auto k = SymbolicSize{"top_k"};
  TensorMatcher({rows, kRowElems}).with_dtype<bf16_t>().with_device(device).verify(x);
  TensorMatcher({rows, k}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({rows, k}).with_dtype<fp32_t>().with_device(device).verify(weights);
  const int64_t m = rows.unwrap();
  top_k = k.unwrap();
  CHECK_HOST(m > 0 && m <= max_rows) << "sparse_row_dispatch: bad row count " << m;
  CHECK_HOST(top_k > 0 && top_k <= kMaxTopK) << "sparse_row_dispatch: bad top_k " << top_k;
  CHECK_HOST(rank >= 0 && rank < kWorld) << "sparse_row_dispatch: bad rank " << rank;
  CHECK_HOST(experts_per_rank > 0) << "sparse_row_dispatch: bad experts_per_rank " << experts_per_rank;
  return m;
}

/// \brief Launch the push half.
/// \param real_rows device address of int64[8] real-row counts, or 0 when every row is real.
/// \param bases device int64[8] of every rank's receive region as mapped in this process.
inline void push(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView weights,
    int64_t real_rows,
    tvm::ffi::TensorView bases,
    int64_t rank,
    int64_t max_rows,
    int64_t experts_per_rank) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  int64_t top_k = 0;
  const int64_t m = verified_source(x, ids, weights, device, rank, max_rows, experts_per_rank, top_k);
  TensorMatcher({kWorld}).with_dtype<int64_t>().with_device(device).verify(bases);
  LaunchKernel(static_cast<uint32_t>(m), kThreads, device.unwrap())(
      push_kernel,
      static_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<const int32_t*>(ids.data_ptr()),
      static_cast<const float*>(weights.data_ptr()),
      reinterpret_cast<const int64_t*>(real_rows),
      static_cast<const int64_t*>(bases.data_ptr()),
      static_cast<uint32_t>(rank),
      static_cast<uint32_t>(max_rows),
      static_cast<uint32_t>(top_k),
      static_cast<uint32_t>(experts_per_rank));
}

/// \brief Launch the proxy half for the pair's m rows.
/// \param err_ptr device address of this rank's u32 error word.
inline void proxy(
    tvm::ffi::TensorView bases,
    int64_t local_base,
    int64_t m,
    int64_t rank,
    int64_t max_rows,
    int64_t timeout_ns,
    int64_t err_ptr) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({kWorld}).with_dtype<int64_t>().with_device(device).verify(bases);
  CHECK_HOST(m > 0 && m <= max_rows) << "sparse_row_dispatch.proxy: bad row count " << m;
  CHECK_HOST(rank >= 0 && rank < kWorld) << "sparse_row_dispatch.proxy: bad rank " << rank;
  CHECK_HOST(local_base != 0 && err_ptr != 0 && timeout_ns > 0) << "sparse_row_dispatch.proxy: bad region or timeout";
  LaunchKernel(static_cast<uint32_t>(m), kThreads, device.unwrap())(
      proxy_kernel,
      static_cast<const int64_t*>(bases.data_ptr()),
      local_base,
      static_cast<uint32_t>(rank),
      static_cast<uint32_t>(max_rows),
      static_cast<unsigned long long>(timeout_ns),
      reinterpret_cast<uint32_t*>(err_ptr));
}

/// \brief Launch the receive half into `out` [8m, 5120] bf16, `out_ids` [8m, top_k] int32 and
/// `out_w` [8m, top_k] fp32; x, ids, weights and real_rows are the ones the push read.
inline void receive(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView out_ids,
    tvm::ffi::TensorView out_w,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView weights,
    int64_t real_rows,
    int64_t local_base,
    int64_t rank,
    int64_t max_rows,
    int64_t experts_per_rank,
    int64_t timeout_ns,
    int64_t err_ptr) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  int64_t top_k = 0;
  const int64_t m = verified_source(x, ids, weights, device, rank, max_rows, experts_per_rank, top_k);
  TensorMatcher({kWorld * m, kRowElems}).with_dtype<bf16_t>().with_device(device).verify(out);
  TensorMatcher({kWorld * m, top_k}).with_dtype<int32_t>().with_device(device).verify(out_ids);
  TensorMatcher({kWorld * m, top_k}).with_dtype<fp32_t>().with_device(device).verify(out_w);
  CHECK_HOST(local_base != 0 && err_ptr != 0 && timeout_ns > 0) << "sparse_row_dispatch.receive: bad region or timeout";
  LaunchKernel(static_cast<uint32_t>(kWorld * m), kThreads, device.unwrap())(
      receive_kernel,
      static_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<int32_t*>(out_ids.data_ptr()),
      static_cast<float*>(out_w.data_ptr()),
      static_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<const int32_t*>(ids.data_ptr()),
      static_cast<const float*>(weights.data_ptr()),
      reinterpret_cast<const int64_t*>(real_rows),
      local_base,
      static_cast<uint32_t>(m),
      static_cast<uint32_t>(rank),
      static_cast<uint32_t>(max_rows),
      static_cast<uint32_t>(top_k),
      static_cast<uint32_t>(experts_per_rank),
      static_cast<unsigned long long>(timeout_ns),
      reinterpret_cast<uint32_t*>(err_ptr));
}

/// \brief Launch the NVFP4-payload push half; arguments as for push().
inline void push_nvfp4(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView weights,
    int64_t real_rows,
    tvm::ffi::TensorView bases,
    int64_t rank,
    int64_t max_rows,
    int64_t experts_per_rank) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  int64_t top_k = 0;
  const int64_t m = verified_source(x, ids, weights, device, rank, max_rows, experts_per_rank, top_k);
  TensorMatcher({kWorld}).with_dtype<int64_t>().with_device(device).verify(bases);
  LaunchKernel(static_cast<uint32_t>(m), kThreads, device.unwrap())(
      push_nvfp4_kernel,
      static_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<const int32_t*>(ids.data_ptr()),
      static_cast<const float*>(weights.data_ptr()),
      reinterpret_cast<const int64_t*>(real_rows),
      static_cast<const int64_t*>(bases.data_ptr()),
      static_cast<uint32_t>(rank),
      static_cast<uint32_t>(max_rows),
      static_cast<uint32_t>(top_k),
      static_cast<uint32_t>(experts_per_rank));
}

/// \brief Launch the NVFP4-payload proxy half; arguments as for proxy().
inline void proxy_nvfp4(
    tvm::ffi::TensorView bases,
    int64_t local_base,
    int64_t m,
    int64_t rank,
    int64_t max_rows,
    int64_t timeout_ns,
    int64_t err_ptr) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({kWorld}).with_dtype<int64_t>().with_device(device).verify(bases);
  CHECK_HOST(m > 0 && m <= max_rows) << "sparse_row_dispatch.proxy_nvfp4: bad row count " << m;
  CHECK_HOST(rank >= 0 && rank < kWorld) << "sparse_row_dispatch.proxy_nvfp4: bad rank " << rank;
  CHECK_HOST(local_base != 0 && err_ptr != 0 && timeout_ns > 0)
      << "sparse_row_dispatch.proxy_nvfp4: bad region or timeout";
  LaunchKernel(static_cast<uint32_t>(m), kThreads, device.unwrap())(
      proxy_nvfp4_kernel,
      static_cast<const int64_t*>(bases.data_ptr()),
      local_base,
      static_cast<uint32_t>(rank),
      static_cast<uint32_t>(max_rows),
      static_cast<unsigned long long>(timeout_ns),
      reinterpret_cast<uint32_t*>(err_ptr));
}

/// \brief Launch the NVFP4-payload receive half into humming's MXFP8 w13 operand.
/// \param out_q [8m, 5120] e4m3 values; rows not delivered are left unwritten.
/// \param out_scale [8m, 40] int32: e8m0 scales of 32-element groups, four per word, low byte first.
/// Other arguments as for receive().
inline void receive_nvfp4(
    tvm::ffi::TensorView out_q,
    tvm::ffi::TensorView out_scale,
    tvm::ffi::TensorView out_ids,
    tvm::ffi::TensorView out_w,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView weights,
    int64_t real_rows,
    int64_t local_base,
    int64_t rank,
    int64_t max_rows,
    int64_t experts_per_rank,
    int64_t timeout_ns,
    int64_t err_ptr) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  int64_t top_k = 0;
  const int64_t m = verified_source(x, ids, weights, device, rank, max_rows, experts_per_rank, top_k);
  TensorMatcher({kWorld * m, kRowElems}).with_dtype<fp8_e4m3_t>().with_device(device).verify(out_q);
  TensorMatcher({kWorld * m, kMxScaleWords}).with_dtype<int32_t>().with_device(device).verify(out_scale);
  TensorMatcher({kWorld * m, top_k}).with_dtype<int32_t>().with_device(device).verify(out_ids);
  TensorMatcher({kWorld * m, top_k}).with_dtype<fp32_t>().with_device(device).verify(out_w);
  CHECK_HOST(local_base != 0 && err_ptr != 0 && timeout_ns > 0)
      << "sparse_row_dispatch.receive_nvfp4: bad region or timeout";
  LaunchKernel(static_cast<uint32_t>(kWorld * m), kThreads, device.unwrap())(
      receive_nvfp4_kernel,
      static_cast<uint8_t*>(out_q.data_ptr()),
      static_cast<uint32_t*>(out_scale.data_ptr()),
      static_cast<int32_t*>(out_ids.data_ptr()),
      static_cast<float*>(out_w.data_ptr()),
      static_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<const int32_t*>(ids.data_ptr()),
      static_cast<const float*>(weights.data_ptr()),
      reinterpret_cast<const int64_t*>(real_rows),
      local_base,
      static_cast<uint32_t>(m),
      static_cast<uint32_t>(rank),
      static_cast<uint32_t>(max_rows),
      static_cast<uint32_t>(top_k),
      static_cast<uint32_t>(experts_per_rank),
      static_cast<unsigned long long>(timeout_ns),
      reinterpret_cast<uint32_t*>(err_ptr));
}

}  // namespace sglang::sparse_row_dispatch

#endif  // SGL_SPARSE_ROW_DISPATCH_DEVICE_ONLY
