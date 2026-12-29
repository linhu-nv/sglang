// SPDX-License-Identifier: Apache-2.0
// Sparse-row FP8 push reduce-scatter for the attention-DP x EP8 MoE combine.
//
// Contract (8 ranks, rows of exactly 5120 bf16, 0 < m <= max_rows):
//   input  [8 * m, 5120] bf16 on every rank. Rows [d * m, (d + 1) * m) are this
//          rank's routed-expert partials for rank d's tokens. Under EP8 with
//          top-6 of 384 experts about 45% of them are exactly zero (the token
//          has no expert on this rank), and those rows are never sent.
//   output [m, 5120] bf16: for each of this rank's rows, the fp32 sum of the
//          source ranks' contributions in a fixed order, rounded once to bf16.
// Numerics: a sent row is quantized exactly like sgl_per_token_quant_fp8
//   (scale = amax / 448, v = clamp(x * (1 / scale), +-448), e4m3 RN satfinite)
//   and dequantized as q * scale, which is the b12x two-shot wire format. A row
//   whose amax is 0 (or whose 1 / scale overflows) is sent as "absent" and
//   contributes exactly 0.
//
// Two schedules share one receive region per rank (cudaIpc-shared, zeroed):
//   payload [kSlots][max_rows][5120] e4m3, then tag [kSlots][max_rows] u32.
//   tag 0 = empty, 0xFFFFFFFF = absent row (no payload), anything else = the
//   float bits of the row's (positive) scale.
// * flat (push_kernel + wait_reduce_kernel): slot s = source rank; every row
//   is pushed straight to its home rank, so a cross-island row crosses the
//   socket once per source.
// * island (island_push + island_proxy_reduce + island_home_reduce), the
//   b12x 2-island tree made sparse: islands are ranks 0-3 and 4-7, the pair
//   of rank r is r ^ 4. A row homed in the own island goes to its home (slot =
//   source island index); a row homed in the other island goes to the home's
//   pair, its proxy (slot 4 + source island index). The proxy sums its 4
//   island contributions in fp32, requantizes once and pushes one row across
//   the socket into the home's slot 8; the home sums its 4 island
//   contributions plus slot 8. A rank's own contribution is read from its bf16
//   input and never quantized. The cross row has two quantization points, like
//   b12x's ts4 -> requant -> ts2 path.
// Protocol: a pusher writes the payload with weak 16 B stores, then (after a
//   CTA barrier) thread 0 stores the tag with st.release.sys. A reader polls the
//   tag with ld.relaxed.sys, re-reads it with ld.acquire.sys, resets it to 0 and
//   sums the payloads. Every tag a call writes is consumed by the same call, so
//   all tags read empty between calls. One buffer is safe because every caller
//   separates two combines with a collective that all 8 ranks must enter (the
//   MoE dispatch all-gather): a rank can only start the next push after every
//   peer has finished (and reset) its previous reduce. Island waits depend only
//   on peers' island_push and the pair's island_proxy_reduce, so they cannot
//   form a cycle.
// A wait never traps: after timeout_ns it ORs a bit into *err (printing once),
//   treats the row as absent and returns; the caller checks *err.
//
// The device section compiles standalone (define SGL_SPARSE_ROW_RS_DEVICE_ONLY)
// so the protocol can be tested without tvm-ffi.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace sglang::sparse_row_rs {

constexpr int kWorld = 8;
constexpr int kIsland = 4;
constexpr int kIslandPushJobs = 2 * (kIsland - 1);  // per row: 3 peers x {proxy row, home row}
constexpr int kSlots = kWorld + 1;                  // flat: 8 sources; island: home 0-3, proxy 4-7, cross 8
constexpr int kCrossSlot = kWorld;
constexpr int kRowElems = 5120;
constexpr int kElemsPerThread = 16;                    // 2 x 16 B of bf16 in, 16 B of e4m3 out
constexpr int kThreads = kRowElems / kElemsPerThread;  // 320
constexpr int kWarps = kThreads / 32;
constexpr uint32_t kTagEmpty = 0u;
constexpr uint32_t kTagAbsent = 0xFFFFFFFFu;
constexpr float kFp8Max = 448.0f;
// Bits of the error word, one per waiting kernel.
constexpr uint32_t kErrFlatWait = 1u;
constexpr uint32_t kErrIslandProxy = 2u;
constexpr uint32_t kErrIslandHome = 4u;

__host__ __device__ inline size_t payload_bytes(uint32_t max_rows) {
  return static_cast<size_t>(kSlots) * max_rows * kRowElems;
}

__host__ __device__ inline size_t region_bytes(uint32_t max_rows) {
  return payload_bytes(max_rows) + static_cast<size_t>(kSlots) * max_rows * sizeof(uint32_t);
}

__device__ __forceinline__ uint8_t* slot_row(uint8_t* region, uint32_t slot, uint32_t r, uint32_t max_rows) {
  return region + (static_cast<size_t>(slot) * max_rows + r) * kRowElems;
}

__device__ __forceinline__ uint32_t* slot_tag(uint8_t* region, uint32_t slot, uint32_t r, uint32_t max_rows) {
  return reinterpret_cast<uint32_t*>(region + payload_bytes(max_rows)) + static_cast<size_t>(slot) * max_rows + r;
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

__device__ __forceinline__ unsigned long long globaltimer_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ void unpack_bf16x8(const uint4& raw, float* out) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(h[i]);
    out[2 * i] = f.x;
    out[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float* in) {
  uint4 raw;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    h[i] = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
  }
  return raw;
}

/// This thread's 16 columns of bf16 row `row` of a [*, 5120] tensor, as fp32.
__device__ __forceinline__ void load_bf16_row(const __nv_bfloat16* base, size_t row, uint32_t t, float* x) {
  const uint4* src = reinterpret_cast<const uint4*>(base + row * kRowElems) + 2 * t;
  unpack_bf16x8(src[0], x);
  unpack_bf16x8(src[1], x + 8);
}

__device__ __forceinline__ void add_bf16_row(const __nv_bfloat16* base, size_t row, uint32_t t, float* acc) {
  float x[kElemsPerThread];
  load_bf16_row(base, row, t, x);
#pragma unroll
  for (int i = 0; i < kElemsPerThread; ++i) {
    acc[i] += x[i];
  }
}

/// acc += dequant(this thread's 16 e4m3 bytes of `row`) for a present tag; nothing for an absent one.
__device__ __forceinline__ void add_fp8_row(const uint8_t* row, uint32_t tag, uint32_t t, float* acc) {
  if (tag == kTagAbsent) return;
  const float scale = __uint_as_float(tag);
  const uint4 q = ld_relaxed_sys_v4(row + static_cast<size_t>(t) * kElemsPerThread);
  const uint8_t* qb = reinterpret_cast<const uint8_t*>(&q);
#pragma unroll
  for (int i = 0; i < kElemsPerThread; ++i) {
    __nv_fp8_e4m3 f;
    f.__x = qb[i];
    acc[i] += static_cast<float>(f) * scale;
  }
}

/// Block-wide: send this CTA's row (16 values per thread) as e4m3 + scale into a
/// receive slot (often on a peer), or an absent tag when the row is all zero.
/// Every thread of the CTA must call it.
__device__ __forceinline__ void send_row(const float* x, uint8_t* dst_row, uint32_t* dst_tag, float* s_warp_max) {
  const uint32_t t = threadIdx.x;
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < kElemsPerThread; ++i) {
    amax = fmaxf(amax, fabsf(x[i]));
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
  // A scale this small cannot round-trip (1 / scale is inf); such a row is below bf16 resolution of any sum.
  if (amax == 0.0f || isinf(scale_inv)) {
    if (t == 0) st_relaxed_sys_u32(dst_tag, kTagAbsent);  // no payload to order behind the tag
    return;
  }
  uint4 q;
  uint8_t* qb = reinterpret_cast<uint8_t*>(&q);
#pragma unroll
  for (int i = 0; i < kElemsPerThread; ++i) {
    const float v = fmaxf(fminf(x[i] * scale_inv, kFp8Max), -kFp8Max);
    qb[i] = static_cast<__nv_fp8_e4m3>(v).__x;
  }
  st_global_v4(dst_row + static_cast<size_t>(t) * kElemsPerThread, q);
  // Every thread's payload store precedes the barrier; thread 0's release then
  // orders all of them before the tag at system scope.
  __syncthreads();
  if (t == 0) st_release_sys_u32(dst_tag, __float_as_uint(scale));
}

/// Wait for one tag, consume it (reset to empty) and return it. On timeout set
/// `err_bit` in *err and return absent; the combine is then wrong and the
/// caller must stop using the schedule.
__device__ __forceinline__ uint32_t take_tag(
    uint32_t* tag,
    unsigned long long timeout_ns,
    uint32_t* err,
    uint32_t err_bit,
    uint32_t rank,
    uint32_t slot,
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
              "[sparse_row_rs] rank %u: slot %u row %u still empty after %llu ns (error bit %u); "
              "a peer stopped or the protocol broke\n",
              rank,
              slot,
              r,
              timeout_ns,
              err_bit);
        }
        return kTagAbsent;
      }
    } while (v == kTagEmpty);
  }
  // Acquire side of the push's release; the payload loads follow it via a CTA barrier.
  v = ld_acquire_sys_u32(tag);
  // Consumed: the slot belongs to the next combine (which no peer can start
  // before this kernel has finished, see the protocol note above).
  st_relaxed_sys_u32(tag, kTagEmpty);
  return v;
}

/// Flat: one CTA per (row r, destination): blockIdx.x = r * 8 + j, dst = (rank + 1 + j) % 8,
/// so peers are served first and the own slot last, and consecutive CTAs spread over
/// all destinations.
__global__ void __launch_bounds__(kThreads) push_kernel(
    const __nv_bfloat16* __restrict__ input,
    const int64_t* __restrict__ bases,
    uint32_t m,
    uint32_t rank,
    uint32_t max_rows) {
  __shared__ float s_warp_max[kWarps];
  const uint32_t j = blockIdx.x % kWorld;
  const uint32_t r = blockIdx.x / kWorld;
  const uint32_t dst = (rank + 1 + j) % kWorld;
  float x[kElemsPerThread];
  load_bf16_row(input, static_cast<size_t>(dst) * m + r, threadIdx.x, x);
  uint8_t* region = reinterpret_cast<uint8_t*>(bases[dst]);
  send_row(x, slot_row(region, rank, r, max_rows), slot_tag(region, rank, r, max_rows), s_warp_max);
}

/// Flat: one CTA per output row. Threads 0..7 each wait for one source's tag and
/// publish it through shared memory; then every thread sums its 16 columns over
/// the sources in rank order.
__global__ void __launch_bounds__(kThreads) wait_reduce_kernel(
    __nv_bfloat16* __restrict__ out,
    int64_t local_base,
    uint32_t m,
    uint32_t rank,
    uint32_t max_rows,
    unsigned long long timeout_ns,
    uint32_t* err) {
  __shared__ uint32_t s_tag[kWorld];
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  uint8_t* region = reinterpret_cast<uint8_t*>(local_base);
  if (t < kWorld) {
    s_tag[t] = take_tag(slot_tag(region, t, r, max_rows), timeout_ns, err, kErrFlatWait, rank, t, r);
  }
  __syncthreads();

  float acc[kElemsPerThread];
#pragma unroll
  for (int i = 0; i < kElemsPerThread; ++i) {
    acc[i] = 0.0f;
  }
#pragma unroll 1
  for (int s = 0; s < kWorld; ++s) {
    add_fp8_row(slot_row(region, s, r, max_rows), s_tag[s], t, acc);
  }
  uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(r) * kRowElems) + 2 * t;
  dst[0] = pack_bf16x8(acc);
  dst[1] = pack_bf16x8(acc + 8);
}

/// Island: one CTA per (row r, job j), blockIdx.x = r * 6 + j. Peer k = j % 3 is the
/// island member (rank & 4) | ((rank + 1 + k) & 3). Jobs 0-2 send the row homed at
/// peer ^ 4 to its proxy `peer` (slot 4 + own island index); jobs 3-5 send the row
/// homed at `peer` (slot own island index). Rows homed at the own rank or its pair are
/// read by the reduce kernels straight from `input`.
__global__ void __launch_bounds__(kThreads) island_push_kernel(
    const __nv_bfloat16* __restrict__ input,
    const int64_t* __restrict__ bases,
    uint32_t m,
    uint32_t rank,
    uint32_t max_rows) {
  __shared__ float s_warp_max[kWarps];
  const uint32_t j = blockIdx.x % kIslandPushJobs;
  const uint32_t r = blockIdx.x / kIslandPushJobs;
  const uint32_t me = rank & (kIsland - 1);
  const uint32_t peer = (rank & kIsland) | ((me + 1 + j % (kIsland - 1)) & (kIsland - 1));
  const bool via_proxy = j < kIsland - 1;
  const uint32_t home = via_proxy ? (peer ^ kIsland) : peer;
  const uint32_t slot = via_proxy ? kIsland + me : me;
  float x[kElemsPerThread];
  load_bf16_row(input, static_cast<size_t>(home) * m + r, threadIdx.x, x);
  uint8_t* region = reinterpret_cast<uint8_t*>(bases[peer]);
  send_row(x, slot_row(region, slot, r, max_rows), slot_tag(region, slot, r, max_rows), s_warp_max);
}

/// Island: one CTA per row r homed at the pair (rank ^ 4). Sums the 4 island
/// contributions in island order (the own one from `input`, unquantized) in fp32,
/// then sends the sum as one e4m3 row into the pair's cross slot.
__global__ void __launch_bounds__(kThreads) island_proxy_reduce_kernel(
    const __nv_bfloat16* __restrict__ input,
    int64_t local_base,
    int64_t pair_base,
    uint32_t m,
    uint32_t rank,
    uint32_t max_rows,
    unsigned long long timeout_ns,
    uint32_t* err) {
  __shared__ uint32_t s_tag[kIsland];
  __shared__ float s_warp_max[kWarps];
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t me = rank & (kIsland - 1);
  uint8_t* region = reinterpret_cast<uint8_t*>(local_base);
  if (t < kIsland) {
    s_tag[t] = t == me ? kTagAbsent
                       : take_tag(slot_tag(region, kIsland + t, r, max_rows), timeout_ns, err, kErrIslandProxy, rank,
                                  kIsland + t, r);
  }
  __syncthreads();

  float acc[kElemsPerThread];
#pragma unroll
  for (int i = 0; i < kElemsPerThread; ++i) {
    acc[i] = 0.0f;
  }
#pragma unroll 1
  for (uint32_t i = 0; i < kIsland; ++i) {
    if (i == me) {
      add_bf16_row(input, static_cast<size_t>(rank ^ kIsland) * m + r, t, acc);
    } else {
      add_fp8_row(slot_row(region, kIsland + i, r, max_rows), s_tag[i], t, acc);
    }
  }
  uint8_t* pair_region = reinterpret_cast<uint8_t*>(pair_base);
  send_row(acc, slot_row(pair_region, kCrossSlot, r, max_rows), slot_tag(pair_region, kCrossSlot, r, max_rows), s_warp_max);
}

/// Island: one CTA per own row r. Sums the 4 island contributions in island order
/// (the own one from `input`) and then the pair's cross row in fp32, rounding once to bf16.
__global__ void __launch_bounds__(kThreads) island_home_reduce_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ input,
    int64_t local_base,
    uint32_t m,
    uint32_t rank,
    uint32_t max_rows,
    unsigned long long timeout_ns,
    uint32_t* err) {
  __shared__ uint32_t s_tag[kIsland + 1];
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t me = rank & (kIsland - 1);
  uint8_t* region = reinterpret_cast<uint8_t*>(local_base);
  if (t <= kIsland) {
    const uint32_t slot = t < kIsland ? t : kCrossSlot;
    s_tag[t] = t == me ? kTagAbsent
                       : take_tag(slot_tag(region, slot, r, max_rows), timeout_ns, err, kErrIslandHome, rank, slot, r);
  }
  __syncthreads();

  float acc[kElemsPerThread];
#pragma unroll
  for (int i = 0; i < kElemsPerThread; ++i) {
    acc[i] = 0.0f;
  }
#pragma unroll 1
  for (uint32_t i = 0; i < kIsland; ++i) {
    if (i == me) {
      add_bf16_row(input, static_cast<size_t>(rank) * m + r, t, acc);
    } else {
      add_fp8_row(slot_row(region, i, r, max_rows), s_tag[i], t, acc);
    }
  }
  add_fp8_row(slot_row(region, kCrossSlot, r, max_rows), s_tag[kIsland], t, acc);
  uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(r) * kRowElems) + 2 * t;
  dst[0] = pack_bf16x8(acc);
  dst[1] = pack_bf16x8(acc + 8);
}

// ---- Narrower island payloads ----
// Same region, slots, tags, schedule and summation order as the e4m3 island kernels above; a
// present row uses the start of its 5120 B slot, and own contributions are still read unquantized
// from `input`. Lane t's 16 elements [16t, 16t + 16) form one NVFP4 block; an MX group of 32 is the
// lane pair (2g, 2g + 1).
// * nvfp4 (2880 B): e2m1 codes (element 2i in the low nibble of byte i) in [0, 2560), one e4m3
//   scale per lane in [2560, 2880); the tag is the fp32 row scale amax / (6 * 448), so an element
//   is e2m1 * e4m3 scale * row scale (sparse_row_dispatch.cuh's push_nvfp4 recipe).
// * mxfp6 (4000 B): e2m3 codes split into planes: their low 4 bits in [0, 2560) laid out like
//   nvfp4, their top 2 bits (magnitude bit 4, then the sign) in [2560, 3840), 2 bits per element
//   and 4 B per lane; one e8m0 scale per group in [3840, 4000), the group max rounded up to a power
//   of two times 7.5; the tag is kTagPresent.
enum PayloadKind : int64_t { kPayloadFp8 = 0, kPayloadNvfp4 = 1, kPayloadMxfp6 = 2 };
constexpr uint32_t kTagPresent = 1u;
constexpr int kNibbleBytes = kRowElems / 2;
constexpr int kFp4ScaleOffset = kNibbleBytes;
constexpr int kFp4PayloadBytes = kNibbleBytes + kRowElems / kElemsPerThread;
constexpr int kFp6HighOffset = kNibbleBytes;
constexpr int kFp6ScaleOffset = kFp6HighOffset + kRowElems / 4;
constexpr int kFp6PayloadBytes = kFp6ScaleOffset + kRowElems / 32;
constexpr float kFp4Max = 6.0f;
constexpr float kFp6Max = 7.5f;
// Below this a row goes as absent; its e4m3 block scales would underflow anyway.
constexpr float kLowBitMinAmax = 1e-30f;
// Floor of an MX group's scale, as humming's process_input (quantization.cuh, quant_group).
constexpr float kMxMinScale = 1e-30f;

static_assert(kFp4PayloadBytes == 2880 && kFp6PayloadBytes == 4000, "payload layout");
static_assert(kFp4PayloadBytes % 16 == 0 && kFp6PayloadBytes % 16 == 0, "16 B aligned payloads");

__device__ __forceinline__ void st_global_v2(void* ptr, const uint2& v) {
  asm volatile("st.global.v2.b32 [%0], {%1, %2};" ::"l"(ptr), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ void st_global_u32(void* ptr, uint32_t v) {
  asm volatile("st.global.u32 [%0], %1;" ::"l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void st_global_u8(void* ptr, uint32_t v) {
  asm volatile("st.global.u8 [%0], %1;" ::"l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ uint2 ld_relaxed_sys_v2(const void* ptr) {
  uint2 v;
  asm volatile("ld.relaxed.sys.global.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t ld_relaxed_sys_b32(const void* ptr) {
  uint32_t v;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t ld_relaxed_sys_u8(const void* ptr) {
  uint32_t v;
  asm volatile("ld.relaxed.sys.global.u8 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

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

/// e2m3 code of x (magnitude in bits 0-4, sign in bit 5): round to nearest even, saturating at 7.5.
/// Steps are 1/8 below 2 (subnormals included), 1/4 in [2, 4) and 1/2 in [4, 7.5], so each binade
/// rounds on an integer grid and a carry lands on the next binade's first code.
__device__ __forceinline__ uint32_t e2m3_code(float x) {
  const float a = fminf(fabsf(x), kFp6Max);
  const uint32_t mag = a < 2.0f   ? __float2uint_rn(a * 8.0f)
                       : a < 4.0f ? __float2uint_rn(a * 4.0f) + 8u
                                  : __float2uint_rn(a * 2.0f) + 16u;
  return mag | (x < 0.0f ? 32u : 0u);
}

__device__ __forceinline__ float e2m3_value(uint32_t code) {
  const uint32_t mag = code & 31u;
  const float a = mag < 16u   ? 0.125f * static_cast<float>(mag)
                  : mag < 24u ? 0.25f * static_cast<float>(mag - 8u)
                              : 0.5f * static_cast<float>(mag - 16u);
  return (code & 32u) ? -a : a;
}

struct Nvfp4Payload {
  /// Writes lane t's block of a row whose max is `amax`; returns the row's tag.
  __device__ static __forceinline__ uint32_t
  store(const float* x, float block_amax, float amax, uint8_t* dst_row, uint32_t t) {
    const float row_scale = amax / (kFp4Max * kFp8Max);
    const uint32_t scale_byte = e4m3_round_up(block_amax / (kFp4Max * row_scale));
    const float block_scale = e4m3_value(scale_byte) * row_scale;
    const float inv = block_scale > 0.0f ? 1.0f / block_scale : 0.0f;
    uint32_t nibbles[2] = {0u, 0u};
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
      nibbles[i / 8] |= e2m1_code(x[i] * inv) << (4 * (i % 8));
    }
    st_global_v2(dst_row + static_cast<size_t>(t) * (kElemsPerThread / 2), make_uint2(nibbles[0], nibbles[1]));
    st_global_u8(dst_row + kFp4ScaleOffset + t, scale_byte);
    return __float_as_uint(row_scale);
  }

  /// acc += lane t's 16 dequantized elements of a present row.
  __device__ static __forceinline__ void add(const uint8_t* row, uint32_t tag, uint32_t t, float* acc) {
    const uint2 q = ld_relaxed_sys_v2(row + static_cast<size_t>(t) * (kElemsPerThread / 2));
    const float block_scale = e4m3_value(ld_relaxed_sys_u8(row + kFp4ScaleOffset + t)) * __uint_as_float(tag);
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
      const uint32_t word = i < 8 ? q.x : q.y;
      acc[i] += e2m1_value((word >> (4 * (i % 8))) & 0xFu) * block_scale;
    }
  }
};

struct Mxfp6Payload {
  /// Every lane of the warp must call (the group max and the scale bytes go through shuffles).
  __device__ static __forceinline__ uint32_t
  store(const float* x, float block_amax, float /*amax*/, uint8_t* dst_row, uint32_t t) {
    const float group_amax = fmaxf(block_amax, __shfl_xor_sync(0xffffffffu, block_amax, 1));
    const float raw = fmaxf(group_amax / kFp6Max, kMxMinScale);
    // Round the scale up to a power of two: the group max lands in (3.75, 7.5].
    const uint32_t scale_bits = (__float_as_uint(raw) + 0x007FFFFFu) & 0x7F800000u;
    const float multiplier = 1.0f / __uint_as_float(scale_bits);
    uint32_t low[2] = {0u, 0u};
    uint32_t high = 0u;
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
      const uint32_t code = e2m3_code(x[i] * multiplier);
      low[i / 8] |= (code & 0xFu) << (4 * (i % 8));
      high |= (code >> 4) << (2 * i);
    }
    st_global_v2(dst_row + static_cast<size_t>(t) * (kElemsPerThread / 2), make_uint2(low[0], low[1]));
    st_global_u32(dst_row + kFp6HighOffset + static_cast<size_t>(t) * 4, high);
    // Scale word w holds groups 4w..4w+3, the groups of lanes 8w, 8w + 2, 8w + 4 and 8w + 6.
    const uint32_t e8m0 = scale_bits >> 23;
    const uint32_t base = (t & 31u) & ~7u;
    const uint32_t b0 = __shfl_sync(0xffffffffu, e8m0, base);
    const uint32_t b1 = __shfl_sync(0xffffffffu, e8m0, base + 2);
    const uint32_t b2 = __shfl_sync(0xffffffffu, e8m0, base + 4);
    const uint32_t b3 = __shfl_sync(0xffffffffu, e8m0, base + 6);
    if ((t & 7u) == 0) {
      st_global_u32(dst_row + kFp6ScaleOffset + static_cast<size_t>(t / 8) * 4, b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    return kTagPresent;
  }

  __device__ static __forceinline__ void add(const uint8_t* row, uint32_t /*tag*/, uint32_t t, float* acc) {
    const uint2 low = ld_relaxed_sys_v2(row + static_cast<size_t>(t) * (kElemsPerThread / 2));
    const uint32_t high = ld_relaxed_sys_b32(row + kFp6HighOffset + static_cast<size_t>(t) * 4);
    const float scale = __uint_as_float(ld_relaxed_sys_u8(row + kFp6ScaleOffset + t / 2) << 23);
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
      const uint32_t word = i < 8 ? low.x : low.y;
      const uint32_t code = ((word >> (4 * (i % 8))) & 0xFu) | (((high >> (2 * i)) & 3u) << 4);
      acc[i] += e2m3_value(code) * scale;
    }
  }
};

/// send_row with payload P: an all-zero (or below kLowBitMinAmax) row goes as absent.
template <class P>
__device__ __forceinline__ void send_row_packed(const float* x, uint8_t* dst_row, uint32_t* dst_tag, float* s_warp_max) {
  const uint32_t t = threadIdx.x;
  float block_amax = 0.0f;
#pragma unroll
  for (int i = 0; i < kElemsPerThread; ++i) {
    block_amax = fmaxf(block_amax, fabsf(x[i]));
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
  // Also false for a NaN max.
  if (!(amax >= kLowBitMinAmax)) {
    if (t == 0) st_relaxed_sys_u32(dst_tag, kTagAbsent);
    return;
  }
  const uint32_t tag = P::store(x, block_amax, amax, dst_row, t);
  __syncthreads();
  if (t == 0) st_release_sys_u32(dst_tag, tag);
}

template <class P>
__device__ __forceinline__ void add_packed_row(const uint8_t* row, uint32_t tag, uint32_t t, float* acc) {
  if (tag == kTagAbsent) return;
  P::add(row, tag, t, acc);
}

/// island_push_kernel with payload P.
template <class P>
__device__ __forceinline__ void island_push_body(
    const __nv_bfloat16* __restrict__ input, const int64_t* __restrict__ bases, uint32_t m, uint32_t rank,
    uint32_t max_rows, float* s_warp_max) {
  const uint32_t j = blockIdx.x % kIslandPushJobs;
  const uint32_t r = blockIdx.x / kIslandPushJobs;
  const uint32_t me = rank & (kIsland - 1);
  const uint32_t peer = (rank & kIsland) | ((me + 1 + j % (kIsland - 1)) & (kIsland - 1));
  const bool via_proxy = j < kIsland - 1;
  const uint32_t home = via_proxy ? (peer ^ kIsland) : peer;
  const uint32_t slot = via_proxy ? kIsland + me : me;
  float x[kElemsPerThread];
  load_bf16_row(input, static_cast<size_t>(home) * m + r, threadIdx.x, x);
  uint8_t* region = reinterpret_cast<uint8_t*>(bases[peer]);
  send_row_packed<P>(x, slot_row(region, slot, r, max_rows), slot_tag(region, slot, r, max_rows), s_warp_max);
}

/// island_proxy_reduce_kernel with payload P (the cross row is requantized once, in P).
template <class P>
__device__ __forceinline__ void island_proxy_reduce_body(
    const __nv_bfloat16* __restrict__ input, int64_t local_base, int64_t pair_base, uint32_t m, uint32_t rank,
    uint32_t max_rows, unsigned long long timeout_ns, uint32_t* err, uint32_t* s_tag, float* s_warp_max) {
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t me = rank & (kIsland - 1);
  uint8_t* region = reinterpret_cast<uint8_t*>(local_base);
  if (t < kIsland) {
    s_tag[t] = t == me ? kTagAbsent
                       : take_tag(slot_tag(region, kIsland + t, r, max_rows), timeout_ns, err, kErrIslandProxy, rank,
                                  kIsland + t, r);
  }
  __syncthreads();

  float acc[kElemsPerThread];
#pragma unroll
  for (int i = 0; i < kElemsPerThread; ++i) {
    acc[i] = 0.0f;
  }
#pragma unroll 1
  for (uint32_t i = 0; i < kIsland; ++i) {
    if (i == me) {
      add_bf16_row(input, static_cast<size_t>(rank ^ kIsland) * m + r, t, acc);
    } else {
      add_packed_row<P>(slot_row(region, kIsland + i, r, max_rows), s_tag[i], t, acc);
    }
  }
  uint8_t* pair_region = reinterpret_cast<uint8_t*>(pair_base);
  send_row_packed<P>(
      acc, slot_row(pair_region, kCrossSlot, r, max_rows), slot_tag(pair_region, kCrossSlot, r, max_rows), s_warp_max);
}

/// island_home_reduce_kernel with payload P.
template <class P>
__device__ __forceinline__ void island_home_reduce_body(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ input, int64_t local_base, uint32_t m,
    uint32_t rank, uint32_t max_rows, unsigned long long timeout_ns, uint32_t* err, uint32_t* s_tag) {
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t me = rank & (kIsland - 1);
  uint8_t* region = reinterpret_cast<uint8_t*>(local_base);
  if (t <= kIsland) {
    const uint32_t slot = t < kIsland ? t : kCrossSlot;
    s_tag[t] = t == me ? kTagAbsent
                       : take_tag(slot_tag(region, slot, r, max_rows), timeout_ns, err, kErrIslandHome, rank, slot, r);
  }
  __syncthreads();

  float acc[kElemsPerThread];
#pragma unroll
  for (int i = 0; i < kElemsPerThread; ++i) {
    acc[i] = 0.0f;
  }
#pragma unroll 1
  for (uint32_t i = 0; i < kIsland; ++i) {
    if (i == me) {
      add_bf16_row(input, static_cast<size_t>(rank) * m + r, t, acc);
    } else {
      add_packed_row<P>(slot_row(region, i, r, max_rows), s_tag[i], t, acc);
    }
  }
  add_packed_row<P>(slot_row(region, kCrossSlot, r, max_rows), s_tag[kIsland], t, acc);
  uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(r) * kRowElems) + 2 * t;
  dst[0] = pack_bf16x8(acc);
  dst[1] = pack_bf16x8(acc + 8);
}

// One named kernel per stage and payload, so traces and kernel counts show which payload ran.
#define SGL_SPARSE_ROW_RS_PACKED_KERNELS(NAME, PAYLOAD)                                                             \
  __global__ void __launch_bounds__(kThreads) island_push_##NAME##_kernel(                                          \
      const __nv_bfloat16* __restrict__ input, const int64_t* __restrict__ bases, uint32_t m, uint32_t rank,         \
      uint32_t max_rows) {                                                                                           \
    __shared__ float s_warp_max[kWarps];                                                                             \
    island_push_body<PAYLOAD>(input, bases, m, rank, max_rows, s_warp_max);                                        \
  }                                                                                                                  \
  __global__ void __launch_bounds__(kThreads) island_proxy_reduce_##NAME##_kernel(                                  \
      const __nv_bfloat16* __restrict__ input, int64_t local_base, int64_t pair_base, uint32_t m, uint32_t rank,     \
      uint32_t max_rows, unsigned long long timeout_ns, uint32_t* err) {                                             \
    __shared__ uint32_t s_tag[kIsland];                                                                              \
    __shared__ float s_warp_max[kWarps];                                                                             \
    island_proxy_reduce_body<PAYLOAD>(                                                                             \
        input, local_base, pair_base, m, rank, max_rows, timeout_ns, err, s_tag, s_warp_max);                        \
  }                                                                                                                  \
  __global__ void __launch_bounds__(kThreads) island_home_reduce_##NAME##_kernel(                                   \
      __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ input, int64_t local_base, uint32_t m,      \
      uint32_t rank, uint32_t max_rows, unsigned long long timeout_ns, uint32_t* err) {                              \
    __shared__ uint32_t s_tag[kIsland + 1];                                                                          \
    island_home_reduce_body<PAYLOAD>(out, input, local_base, m, rank, max_rows, timeout_ns, err, s_tag);           \
  }

SGL_SPARSE_ROW_RS_PACKED_KERNELS(nvfp4, Nvfp4Payload)
SGL_SPARSE_ROW_RS_PACKED_KERNELS(mxfp6, Mxfp6Payload)
#undef SGL_SPARSE_ROW_RS_PACKED_KERNELS

}  // namespace sglang::sparse_row_rs

#ifndef SGL_SPARSE_ROW_RS_DEVICE_ONLY

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

namespace sglang::sparse_row_rs {

/// \brief Verify a contiguous [8 * m, 5120] bf16 partial on a CUDA device and return m.
inline int64_t verified_partial_rows(
    tvm::ffi::TensorView input, host::SymbolicDevice& device, int64_t rank, int64_t max_rows, const char* who) {
  using namespace host;
  auto rows = SymbolicSize{"rows"};
  TensorMatcher({rows, kRowElems}).with_dtype<bf16_t>().with_device(device).verify(input);
  const int64_t total = rows.unwrap();
  const int64_t m = total / kWorld;
  RuntimeCheck(total % kWorld == 0 && m > 0 && m <= max_rows, who, ": bad row count ", total);
  RuntimeCheck(rank >= 0 && rank < kWorld, who, ": bad rank ", rank);
  return m;
}

/// \brief Verify a contiguous [m, 5120] bf16 output on a CUDA device and return m.
inline int64_t verified_output_rows(
    tvm::ffi::TensorView out, host::SymbolicDevice& device, int64_t rank, int64_t max_rows, const char* who) {
  using namespace host;
  auto rows = SymbolicSize{"rows"};
  TensorMatcher({rows, kRowElems}).with_dtype<bf16_t>().with_device(device).verify(out);
  const int64_t m = rows.unwrap();
  RuntimeCheck(m > 0 && m <= max_rows, who, ": bad row count ", m);
  RuntimeCheck(rank >= 0 && rank < kWorld, who, ": bad rank ", rank);
  return m;
}

/// \brief Launch the flat push half.
/// \param input contiguous [8 * m, 5120] bf16 partial.
/// \param bases device int64[8] of every rank's receive region (this rank's own included).
inline void push(tvm::ffi::TensorView input, tvm::ffi::TensorView bases, int64_t rank, int64_t max_rows) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  const int64_t m = verified_partial_rows(input, device, rank, max_rows, "sparse_row_rs.push");
  TensorMatcher({kWorld}).with_dtype<int64_t>().with_device(device).verify(bases);
  LaunchKernel(static_cast<uint32_t>(kWorld * m), kThreads, device.unwrap())(
      push_kernel,
      static_cast<const __nv_bfloat16*>(input.data_ptr()),
      static_cast<const int64_t*>(bases.data_ptr()),
      static_cast<uint32_t>(m),
      static_cast<uint32_t>(rank),
      static_cast<uint32_t>(max_rows));
}

/// \brief Launch the flat wait/reduce half into the contiguous [m, 5120] bf16 `out`.
/// \param err_ptr device address of this rank's u32 error word.
inline void wait_reduce(
    tvm::ffi::TensorView out, int64_t local_base, int64_t rank, int64_t max_rows, int64_t timeout_ns, int64_t err_ptr) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  const int64_t m = verified_output_rows(out, device, rank, max_rows, "sparse_row_rs.wait_reduce");
  RuntimeCheck(local_base != 0 && err_ptr != 0 && timeout_ns > 0, "sparse_row_rs.wait_reduce: bad region or timeout");
  LaunchKernel(static_cast<uint32_t>(m), kThreads, device.unwrap())(
      wait_reduce_kernel,
      static_cast<__nv_bfloat16*>(out.data_ptr()),
      local_base,
      static_cast<uint32_t>(m),
      static_cast<uint32_t>(rank),
      static_cast<uint32_t>(max_rows),
      static_cast<unsigned long long>(timeout_ns),
      reinterpret_cast<uint32_t*>(err_ptr));
}

/// \brief Launch the island push (rows homed at the 3 island peers and at their pairs).
inline void island_push(tvm::ffi::TensorView input, tvm::ffi::TensorView bases, int64_t rank, int64_t max_rows) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  const int64_t m = verified_partial_rows(input, device, rank, max_rows, "sparse_row_rs.island_push");
  TensorMatcher({kWorld}).with_dtype<int64_t>().with_device(device).verify(bases);
  LaunchKernel(static_cast<uint32_t>(kIslandPushJobs * m), kThreads, device.unwrap())(
      island_push_kernel,
      static_cast<const __nv_bfloat16*>(input.data_ptr()),
      static_cast<const int64_t*>(bases.data_ptr()),
      static_cast<uint32_t>(m),
      static_cast<uint32_t>(rank),
      static_cast<uint32_t>(max_rows));
}

/// \brief Launch the island proxy reduce for the pair's rows.
/// \param pair_base this process's mapping of the pair's (rank ^ 4) receive region.
inline void island_proxy_reduce(
    tvm::ffi::TensorView input,
    int64_t local_base,
    int64_t pair_base,
    int64_t rank,
    int64_t max_rows,
    int64_t timeout_ns,
    int64_t err_ptr) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  const int64_t m = verified_partial_rows(input, device, rank, max_rows, "sparse_row_rs.island_proxy_reduce");
  RuntimeCheck(
      local_base != 0 && pair_base != 0 && err_ptr != 0 && timeout_ns > 0,
      "sparse_row_rs.island_proxy_reduce: bad region or timeout");
  LaunchKernel(static_cast<uint32_t>(m), kThreads, device.unwrap())(
      island_proxy_reduce_kernel,
      static_cast<const __nv_bfloat16*>(input.data_ptr()),
      local_base,
      pair_base,
      static_cast<uint32_t>(m),
      static_cast<uint32_t>(rank),
      static_cast<uint32_t>(max_rows),
      static_cast<unsigned long long>(timeout_ns),
      reinterpret_cast<uint32_t*>(err_ptr));
}

/// \brief Launch the island home reduce into the contiguous [m, 5120] bf16 `out`.
/// \param input the same [8 * m, 5120] partial the push read (the own rows are summed from it).
inline void island_home_reduce(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView input,
    int64_t local_base,
    int64_t rank,
    int64_t max_rows,
    int64_t timeout_ns,
    int64_t err_ptr) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  const int64_t m = verified_output_rows(out, device, rank, max_rows, "sparse_row_rs.island_home_reduce");
  RuntimeCheck(
      verified_partial_rows(input, device, rank, max_rows, "sparse_row_rs.island_home_reduce") == m,
      "sparse_row_rs.island_home_reduce: input is not [8 * m, 5120]");
  RuntimeCheck(
      local_base != 0 && err_ptr != 0 && timeout_ns > 0, "sparse_row_rs.island_home_reduce: bad region or timeout");
  LaunchKernel(static_cast<uint32_t>(m), kThreads, device.unwrap())(
      island_home_reduce_kernel,
      static_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<const __nv_bfloat16*>(input.data_ptr()),
      local_base,
      static_cast<uint32_t>(m),
      static_cast<uint32_t>(rank),
      static_cast<uint32_t>(max_rows),
      static_cast<unsigned long long>(timeout_ns),
      reinterpret_cast<uint32_t*>(err_ptr));
}

inline void check_packed_payload(int64_t payload, const char* who) {
  host::RuntimeCheck(payload == kPayloadNvfp4 || payload == kPayloadMxfp6, who, ": bad payload ", payload);
}

/// \brief island_push with a narrower payload.
/// \param payload kPayloadNvfp4 or kPayloadMxfp6.
inline void island_push_packed(
    tvm::ffi::TensorView input, tvm::ffi::TensorView bases, int64_t rank, int64_t max_rows, int64_t payload) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  const int64_t m = verified_partial_rows(input, device, rank, max_rows, "sparse_row_rs.island_push_packed");
  TensorMatcher({kWorld}).with_dtype<int64_t>().with_device(device).verify(bases);
  check_packed_payload(payload, "sparse_row_rs.island_push_packed");
  LaunchKernel(static_cast<uint32_t>(kIslandPushJobs * m), kThreads, device.unwrap())(
      payload == kPayloadNvfp4 ? island_push_nvfp4_kernel : island_push_mxfp6_kernel,
      static_cast<const __nv_bfloat16*>(input.data_ptr()),
      static_cast<const int64_t*>(bases.data_ptr()),
      static_cast<uint32_t>(m),
      static_cast<uint32_t>(rank),
      static_cast<uint32_t>(max_rows));
}

/// \brief island_proxy_reduce with a narrower payload (all ranks must use the same one).
inline void island_proxy_reduce_packed(
    tvm::ffi::TensorView input,
    int64_t local_base,
    int64_t pair_base,
    int64_t rank,
    int64_t max_rows,
    int64_t timeout_ns,
    int64_t err_ptr,
    int64_t payload) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  const int64_t m = verified_partial_rows(input, device, rank, max_rows, "sparse_row_rs.island_proxy_reduce_packed");
  RuntimeCheck(
      local_base != 0 && pair_base != 0 && err_ptr != 0 && timeout_ns > 0,
      "sparse_row_rs.island_proxy_reduce_packed: bad region or timeout");
  check_packed_payload(payload, "sparse_row_rs.island_proxy_reduce_packed");
  LaunchKernel(static_cast<uint32_t>(m), kThreads, device.unwrap())(
      payload == kPayloadNvfp4 ? island_proxy_reduce_nvfp4_kernel : island_proxy_reduce_mxfp6_kernel,
      static_cast<const __nv_bfloat16*>(input.data_ptr()),
      local_base,
      pair_base,
      static_cast<uint32_t>(m),
      static_cast<uint32_t>(rank),
      static_cast<uint32_t>(max_rows),
      static_cast<unsigned long long>(timeout_ns),
      reinterpret_cast<uint32_t*>(err_ptr));
}

/// \brief island_home_reduce with a narrower payload (all ranks must use the same one).
inline void island_home_reduce_packed(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView input,
    int64_t local_base,
    int64_t rank,
    int64_t max_rows,
    int64_t timeout_ns,
    int64_t err_ptr,
    int64_t payload) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  const int64_t m = verified_output_rows(out, device, rank, max_rows, "sparse_row_rs.island_home_reduce_packed");
  RuntimeCheck(
      verified_partial_rows(input, device, rank, max_rows, "sparse_row_rs.island_home_reduce_packed") == m,
      "sparse_row_rs.island_home_reduce_packed: input is not [8 * m, 5120]");
  RuntimeCheck(
      local_base != 0 && err_ptr != 0 && timeout_ns > 0,
      "sparse_row_rs.island_home_reduce_packed: bad region or timeout");
  check_packed_payload(payload, "sparse_row_rs.island_home_reduce_packed");
  LaunchKernel(static_cast<uint32_t>(m), kThreads, device.unwrap())(
      payload == kPayloadNvfp4 ? island_home_reduce_nvfp4_kernel : island_home_reduce_mxfp6_kernel,
      static_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<const __nv_bfloat16*>(input.data_ptr()),
      local_base,
      static_cast<uint32_t>(m),
      static_cast<uint32_t>(rank),
      static_cast<uint32_t>(max_rows),
      static_cast<unsigned long long>(timeout_ns),
      reinterpret_cast<uint32_t*>(err_ptr));
}

}  // namespace sglang::sparse_row_rs

#endif  // SGL_SPARSE_ROW_RS_DEVICE_ONLY
