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
// Ring mode (flat schedule only; ep_touch_balance.RingLayout, experts_per_rank primaries per rank):
//   expert e = home * experts_per_rank + i also lives on rank (home + i + 1) % 8 when i < 7, so a
//   row's candidate owners are the homes and replica holders of its experts. Payload goes to the
//   candidates, meta (global ids, weights) to every peer for every real row; out_ids are then
//   the GLOBAL ids and out_w the weights of every real row (-1 / 0 for pad rows), identical on all
//   ranks, and the caller picks the running rank of every route (ep_touch_balance_local_ids).
// Numerics: a remote row is quantized once exactly like sgl_per_token_quant_fp8 (scale = amax /
//   448, e4m3 RN satfinite) and written as bf16(q * scale), the values b12x's flat all-gather
//   writes; own rows are copied unquantized.
//
// Receive region per rank (cudaIpc-shared, zeroed), slot = source rank (the own slot is unused):
//   payload [8][max_rows][5120] e4m3, meta [8][max_rows][16] u32, tag [8][max_rows] u32.
//   meta: global ids in words [0, 7), the owner mask (bit d: rank d owns an expert) in word 7,
//   fp32 weights in words [8, 15). tag 0 = empty, 0xFFFFFFFF = absent, else the scale bits.
// Flat schedule: one CTA per own row quantizes it once and writes it straight to every peer
//   that needs it (absent tags to the others); receive as below. No proxy.
// Island schedule (b12x's 2x4 islands: ranks 0-3 and 4-7, pair r ^ 4):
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

/// Ranks that may run expert e: its home and, in ring mode, the holder of its replica.
__device__ __forceinline__ uint32_t expert_owners(int32_t e, uint32_t experts_per_rank, bool ring) {
  const uint32_t home = static_cast<uint32_t>(e) / experts_per_rank;
  const uint32_t i = static_cast<uint32_t>(e) - home * experts_per_rank;
  uint32_t mask = 1u << home;
  if (ring && i < kWorld - 1) mask |= 1u << ((home + i + 1) % kWorld);
  return mask;
}

/// Owner mask of own row r (0 for a pad row).
__device__ __forceinline__ uint32_t row_owners(
    const int32_t* ids, const int64_t* real_rows, uint32_t rank, uint32_t r, uint32_t top_k,
    uint32_t experts_per_rank, bool ring) {
  uint32_t owners = 0;
  if (row_is_real(real_rows, rank, r)) {
    for (uint32_t k = 0; k < top_k; ++k) {
      const int32_t e = ids[r * top_k + k];
      if (e >= 0 && e < static_cast<int32_t>(kWorld * experts_per_rank)) {
        owners |= expert_owners(e, experts_per_rank, ring);
      }
    }
  }
  return owners;
}

/// Flat push destination j < 7 of `rank`: every other rank.
__device__ __forceinline__ uint32_t flat_dest(uint32_t rank, uint32_t j) {
  return (rank + 1 + j) % kWorld;
}

/// Quantize one 5120-wide bf16 row (this thread's 16 elements) exactly like
/// sgl_per_token_quant_fp8; returns the tag (scale bits, or kTagZeroRow). Block-wide barrier.
__device__ __forceinline__ uint32_t quantize_row(const __nv_bfloat16* row, uint32_t t, float* s_warp_max, uint4& q) {
  float v[kElemsPerThread];
  {
    const uint4* src = reinterpret_cast<const uint4*>(row) + 2 * t;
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
  const float scale = amax / kFp8Max;
  const float scale_inv = 1.0f / scale;
  q = make_uint4(0u, 0u, 0u, 0u);
  // 1 / scale is inf only for rows far below bf16 resolution of any MoE input; they go as zeros.
  if (amax == 0.0f || isinf(scale_inv)) return kTagZeroRow;
  uint8_t* qb = reinterpret_cast<uint8_t*>(&q);
#pragma unroll
  for (int i = 0; i < kElemsPerThread; ++i) {
    const float f = fmaxf(fminf(v[i] * scale_inv, kFp8Max), -kFp8Max);
    qb[i] = static_cast<__nv_fp8_e4m3>(f).__x;
  }
  return __float_as_uint(scale);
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

/// Flat schedule, one CTA per own row r: quantize once and write payload + meta straight to
/// every peer among the row's owners; in ring mode meta also goes to every other peer for a real
/// row. Peers that get nothing read an absent tag.
template <bool kRing>
__global__ void __launch_bounds__(kThreads) flat_push_kernel(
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
  constexpr uint32_t kAll = (1u << kWorld) - 1u;

  const uint32_t owners = row_owners(ids, real_rows, rank, r, top_k, experts_per_rank, kRing);
  const uint32_t payload_to = owners & ~(1u << rank);
  const uint32_t meta_to = (kRing && row_is_real(real_rows, rank, r)) ? (kAll & ~(1u << rank)) : payload_to;
  if (meta_to == 0) {
    if (t < kWorld - 1) {
      uint8_t* region = reinterpret_cast<uint8_t*>(bases[flat_dest(rank, t)]);
      st_relaxed_sys_u32(slot_tag(region, rank, r, max_rows), kTagAbsent);
    }
    return;
  }
  uint4 q = make_uint4(0u, 0u, 0u, 0u);
  // Meta-only rows (no remote owner) carry a present tag; receivers see their mask bit clear.
  uint32_t tag = kTagZeroRow;
  if (payload_to != 0) {
    tag = quantize_row(x + static_cast<size_t>(r) * kRowElems, t, s_warp_max, q);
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
  for (uint32_t i = 0; i < kWorld - 1; ++i) {
    const uint32_t d = flat_dest(rank, (i + r) % (kWorld - 1));
    if ((meta_to >> d) & 1u) {
      uint8_t* region = reinterpret_cast<uint8_t*>(bases[d]);
      if ((payload_to >> d) & 1u) {
        st_global_v4(slot_row(region, rank, r, max_rows) + static_cast<size_t>(t) * kElemsPerThread, q);
      }
      if (t < kMetaWords) st_global_u32(slot_meta(region, rank, r, max_rows) + t, meta);
    }
  }
  // Every thread's stores precede the barrier; each releasing thread then orders all of them
  // before its tag at system scope.
  __syncthreads();
  if (t < kWorld - 1) {
    const uint32_t d = flat_dest(rank, t);
    uint32_t* dst_tag = slot_tag(reinterpret_cast<uint8_t*>(bases[d]), rank, r, max_rows);
    if ((meta_to >> d) & 1u) {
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
    bool ring,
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
      const int32_t e = ids[r * top_k + t];
      out_ids[row * top_k + t] = real ? (ring ? e : local_expert(e, rank, experts_per_rank)) : -1;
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
    const int32_t e = static_cast<int32_t>(s_meta[t]);
    const float w = __uint_as_float(s_meta[kWeightWord + t]);
    // Ring mode: every real row's global ids and weights, whether or not its payload came here.
    out_ids[row * top_k + t] = ring ? e : (owner ? local_expert(e, rank, experts_per_rank) : -1);
    out_w[row * top_k + t] = (ring || owner) ? w : 0.0f;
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

/// \brief Launch the flat-schedule push (no proxy follows); ring != 0 selects ring mode.
inline void flat_push(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView weights,
    int64_t real_rows,
    tvm::ffi::TensorView bases,
    int64_t rank,
    int64_t max_rows,
    int64_t experts_per_rank,
    int64_t ring) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  int64_t top_k = 0;
  const int64_t m = verified_source(x, ids, weights, device, rank, max_rows, experts_per_rank, top_k);
  TensorMatcher({kWorld}).with_dtype<int64_t>().with_device(device).verify(bases);
  CHECK_HOST(!ring || experts_per_rank >= kWorld - 1) << "sparse_row_dispatch: ring needs >= 7 experts per rank";
  const auto kernel = ring ? flat_push_kernel<true> : flat_push_kernel<false>;
  LaunchKernel(static_cast<uint32_t>(m), kThreads, device.unwrap())(
      kernel,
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
/// \param ring nonzero: out_ids get the global ids of every real row (the ring flat push's meta).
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
    int64_t ring,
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
      ring != 0,
      static_cast<unsigned long long>(timeout_ns),
      reinterpret_cast<uint32_t*>(err_ptr));
}

}  // namespace sglang::sparse_row_dispatch

#endif  // SGL_SPARSE_ROW_DISPATCH_DEVICE_ONLY
