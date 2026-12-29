// Stages the predicted hot routed experts of one MoE layer into L2 (persisting lines) while the
// previous layer's combine leaves DRAM idle, and records the experts the previous layer computed.
// A second kernel (own_row_stage_kernel) runs in the layer's own dispatch window, after its router:
// it stages the local slots this rank's own rows route to that cannot run elsewhere (exact, not
// predicted), W13 before W2, while the PCIe-bound row push and receive leave DRAM idle.
// A prefetch returns no data, so the staged layer computes bit-identical outputs whatever is staged.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace moe_l2_stage {

constexpr int kMaxSlots = 64;  // local expert slots per layer; the touched mask is one u64
constexpr int kMaxK = 8;       // staged slots per layer
constexpr int kMaxTensors = 8;  // weight tensors per slot (values and scales of w13 and w2)
constexpr int kMaxSegs = kMaxK * kMaxTensors;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kLine = 128;
constexpr uint32_t kChunkBytes = 64u << 10;
constexpr int kMaxOwnSlots = 16;  // exact slots the dispatch-window stage considers per call
constexpr int kMaxOwnSegs = kMaxOwnSlots * kMaxTensors;
// stats: [0] recorded calls, [1] staged slots checked, [2] hits, [3] planned bytes, [4] issued bytes,
// [5] stage calls, [6] scratch, then the dispatch-window stage: [7] calls, [8] planned bytes,
// [9] issued bytes, [10] exact own-row slots found, [11] slots staged, and [12..14] combine-stage
// calls per toggle mode (off, combine only, combine + dispatch).
constexpr int kNumStats = 15;
// Toggle modes (dev A/B inside one run): the stage kernels derive the mode from the global timer.
constexpr int kModeOff = 0;
constexpr int kModeCombine = 1;
constexpr int kModeBoth = 2;

__device__ __forceinline__ uint64_t globaltimer_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// period_ns <= 0: no toggle (both stages on). Else windows of period_ns of host time (the timer minus
// this GPU's calibrated offset) cycle off -> combine -> both, the same on every rank of a node.
__device__ __forceinline__ int toggle_mode(uint64_t now, int64_t period_ns, int64_t offset_ns) {
  if (period_ns <= 0) return kModeBoth;
  const int64_t host = static_cast<int64_t>(now) - offset_ns;
  if (host <= 0) return kModeBoth;
  return static_cast<int>((host / period_ns) % 3);
}

// Streams [base, base + len) through L2 with L1-bypassing loads under an evict_last policy.
__device__ __forceinline__ void touch_range(uint64_t base, int64_t len, uint64_t policy, uint32_t& acc) {
  constexpr uint32_t kSector = 32;
  constexpr int kUnroll = 8;
  for (int64_t off0s = threadIdx.x * kSector; off0s < len; off0s += kUnroll * kThreads * kSector) {
    uint32_t v[kUnroll][4];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const int64_t off = off0s + static_cast<int64_t>(u) * kThreads * kSector;
      if (off < len) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                     : "=r"(v[u][0]), "=r"(v[u][1]), "=r"(v[u][2]), "=r"(v[u][3])
                     : "l"(base + off), "l"(policy)
                     : "memory");
      } else {
        v[u][0] = v[u][1] = v[u][2] = v[u][3] = 0;
      }
    }
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) acc ^= v[u][0] ^ v[u][1] ^ v[u][2] ^ v[u][3];
  }
}

struct Params {
  const int64_t* __restrict__ spans;  // [layers, tensors, 2]: slot 0 address, bytes per slot
  int32_t* __restrict__ predicted;    // [layers, k]: slots to stage next time, -1 = none
  int32_t* __restrict__ staged;       // [layers, k]: slots staged for the layer's pending call
  int64_t* __restrict__ touched;      // [layers]: bitmask of slots the last recorded call computed
  const int32_t* __restrict__ ids;    // [num_ids]: local slot of each route of record_layer, <0 = elsewhere
  unsigned long long* __restrict__ stats;
  int64_t budget_bytes;
  int64_t deadline_ns;
  int32_t num_ids;
  int32_t record_layer;  // -1 = no record
  int32_t stage_layer;   // -1 = no stage
  int32_t demote_layer;  // -1 = no demote
  int32_t num_tensors;
  int32_t num_slots;
  int32_t k;
  // 0: prefetch.global.L2::evict_last hints; 1: L1-bypassing loads under an evict_last policy, which
  // the memory system cannot drop (one 16 B load per 32 B sector).
  int32_t touch;
  int64_t toggle_period_ns;  // <= 0: no toggle
  int64_t toggle_offset_ns;  // global timer minus host time on this GPU
};

// Byte segments (address, bytes) of the layer's slot list, W13 before W2 per slot, capped at budget.
__device__ __forceinline__ int build_segments(
    const Params& p, int layer, int64_t budget, int64_t* addr, int64_t* bytes, int64_t* first_chunk) {
  const int32_t* slots = (layer == p.stage_layer ? p.predicted : p.staged) + layer * p.k;
  const int64_t* layer_spans = p.spans + static_cast<int64_t>(layer) * p.num_tensors * 2;
  int n = 0;
  int64_t left = budget;
  int64_t chunks = 0;
  for (int j = 0; j < p.k && left > 0; ++j) {
    const int32_t s = slots[j];
    if (s < 0 || s >= p.num_slots) continue;
    for (int t = 0; t < p.num_tensors && left > 0; ++t) {
      const int64_t* row = layer_spans + 2 * t;
      const int64_t per_slot = row[1];
      const int64_t take = per_slot < left ? per_slot : left;
      addr[n] = row[0] + static_cast<int64_t>(s) * per_slot;
      bytes[n] = take;
      first_chunk[n] = chunks;
      chunks += (take + kChunkBytes - 1) / kChunkBytes;
      left -= take;
      ++n;
    }
  }
  first_chunk[n] = chunks;
  return n;
}

__device__ __forceinline__ int find_segment(const int64_t* first_chunk, int num_segs, int64_t c) {
  int seg = 0;
  while (seg + 1 < num_segs && first_chunk[seg + 1] <= c) ++seg;
  return seg;
}

__device__ void record(const Params& p) {
  __shared__ int hist[kMaxSlots];
  for (int i = threadIdx.x; i < kMaxSlots; i += blockDim.x) hist[i] = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < p.num_ids; i += blockDim.x) {
    const int32_t v = p.ids[i];
    if (v >= 0 && v < p.num_slots) atomicAdd(&hist[v], 1);
  }
  __syncthreads();
  if (threadIdx.x != 0) return;
  const int L = p.record_layer;
  uint64_t now = 0;
  for (int s = 0; s < p.num_slots; ++s) {
    if (hist[s] > 0) now |= 1ull << s;
  }
  int checked = 0, hits = 0;
  for (int j = 0; j < p.k; ++j) {
    const int32_t s = p.staged[L * p.k + j];
    if (s < 0 || s >= p.num_slots) continue;
    ++checked;
    hits += (now >> s) & 1ull;
  }
  // Slots computed here in each of the last two calls first (a replica flip is a miss), then by rows.
  const uint64_t prev = static_cast<uint64_t>(p.touched[L]);
  uint64_t taken = 0;
  for (int j = 0; j < p.k; ++j) {
    int best = -1;
    int best_key = 0;
    for (int s = 0; s < p.num_slots; ++s) {
      if (hist[s] == 0 || ((taken >> s) & 1ull)) continue;
      const int key = hist[s] + (((prev >> s) & 1ull) ? (1 << 20) : 0);
      if (key > best_key) {
        best_key = key;
        best = s;
      }
    }
    if (best >= 0) taken |= 1ull << best;
    p.predicted[L * p.k + j] = best;
  }
  p.touched[L] = static_cast<int64_t>(now);
  atomicAdd(p.stats + 0, 1ull);
  atomicAdd(p.stats + 1, static_cast<unsigned long long>(checked));
  atomicAdd(p.stats + 2, static_cast<unsigned long long>(hits));
}

__global__ void __launch_bounds__(kThreads) stage_kernel(const Params __grid_constant__ p) {
  __shared__ int64_t seg_addr[kMaxSegs];
  __shared__ int64_t seg_bytes[kMaxSegs];
  __shared__ int64_t seg_first[kMaxSegs + 1];
  __shared__ int s_num_segs;
  __shared__ uint64_t s_start;

  if (threadIdx.x == 0) s_start = globaltimer_ns();
  __syncthreads();
  const int mode = toggle_mode(s_start, p.toggle_period_ns, p.toggle_offset_ns);
  if (blockIdx.x == 0 && threadIdx.x == 0 && p.stage_layer >= 0) atomicAdd(p.stats + 12 + mode, 1ull);

  // Lines staged for the layer whose GEMMs just ran go back to normal priority, so the set-aside
  // holds only lines that are still ahead of their consumer.
  if (p.demote_layer >= 0) {
    if (threadIdx.x == 0) {
      s_num_segs = build_segments(p, p.demote_layer, INT64_MAX, seg_addr, seg_bytes, seg_first);
    }
    __syncthreads();
    const int n = s_num_segs;
    const int64_t total = seg_first[n];
    for (int64_t c = blockIdx.x; c < total; c += gridDim.x) {
      const int seg = find_segment(seg_first, n, c);
      const int64_t off0 = (c - seg_first[seg]) * kChunkBytes;
      const int64_t rest = seg_bytes[seg] - off0;
      const int64_t len = rest < static_cast<int64_t>(kChunkBytes) ? rest : static_cast<int64_t>(kChunkBytes);
      const uint64_t base = static_cast<uint64_t>(seg_addr[seg] + off0);
      for (int64_t off = threadIdx.x * kLine; off < len; off += kThreads * kLine) {
        asm volatile("applypriority.global.L2::evict_normal [%0], 128;" ::"l"(base + off) : "memory");
      }
    }
    __syncthreads();
  }

  if (p.record_layer >= 0 && blockIdx.x == 0 && p.num_ids > 0) {
    record(p);
    __syncthreads();
  }

  if (p.stage_layer < 0) return;
  if (mode == kModeOff) {
    // Nothing staged: the next record must not count hits for an earlier plan.
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      for (int j = 0; j < p.k; ++j) p.staged[p.stage_layer * p.k + j] = -1;
    }
    return;
  }
  const int32_t* slots = p.predicted + p.stage_layer * p.k;
  if (threadIdx.x == 0) {
    s_num_segs = build_segments(p, p.stage_layer, p.budget_bytes, seg_addr, seg_bytes, seg_first);
  }
  __syncthreads();
  const int n = s_num_segs;
  const int64_t total = seg_first[n];
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    int64_t planned = 0;
    for (int i = 0; i < n; ++i) planned += seg_bytes[i];
    for (int j = 0; j < p.k; ++j) p.staged[p.stage_layer * p.k + j] = slots[j];
    atomicAdd(p.stats + 3, static_cast<unsigned long long>(planned));
    atomicAdd(p.stats + 5, 1ull);
  }
  const uint64_t start = s_start;
  int64_t issued = 0;
  uint64_t policy = 0;
  if (p.touch) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
  uint32_t acc = 0;
  for (int64_t c = blockIdx.x; c < total; c += gridDim.x) {
    // A late stage would contend with the next layer's latency-bound attention; stop issuing.
    if (globaltimer_ns() - start > static_cast<uint64_t>(p.deadline_ns)) break;
    const int seg = find_segment(seg_first, n, c);
    const int64_t off0 = (c - seg_first[seg]) * kChunkBytes;
    const int64_t rest = seg_bytes[seg] - off0;
    const int64_t len = rest < static_cast<int64_t>(kChunkBytes) ? rest : static_cast<int64_t>(kChunkBytes);
    const uint64_t base = static_cast<uint64_t>(seg_addr[seg] + off0);
    if (p.touch) {
      touch_range(base, len, policy, acc);
    } else {
      for (int64_t off = threadIdx.x * kLine; off < len; off += kThreads * kLine) {
        asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(base + off) : "memory");
      }
    }
    issued += len;
  }
  // Keeps the touch loads observable; the XOR of weight bytes equals this constant only by accident,
  // and then only a scratch counter changes.
  if (acc == 0x9E3779B9u) atomicAdd(p.stats + 6, 1ull);
  if (threadIdx.x == 0 && issued > 0) atomicAdd(p.stats + 4, static_cast<unsigned long long>(issued));
}

struct OwnRowParams {
  const int64_t* __restrict__ spans;      // [layers, tensors, 2]: slot 0 address, bytes per slot
  const int32_t* __restrict__ staged;     // [layers, k]: slots the combine stage staged for this call
  const int32_t* __restrict__ ids;        // [num_rows, top_k]: global expert ids of this rank's own rows
  const int64_t* __restrict__ real_rows;  // [dp ranks]: real rows per DP slot; nullptr = every row real
  unsigned long long* __restrict__ stats;
  int64_t* __restrict__ plan_out;  // tests: [1 + 2 * kMaxOwnSegs] segment count, (address, bytes)...
  int64_t budget_bytes;
  int64_t deadline_ns;
  int64_t toggle_period_ns;
  int64_t toggle_offset_ns;
  int32_t num_rows;
  int32_t top_k;
  int32_t row_rank;  // this rank's index into real_rows
  int32_t ep_rank;
  int32_t ep_size;
  int32_t num_local_primary;  // ring layout: primaries [0, ep - 1) hold a replica on another rank
  int32_t layer;
  int32_t num_tensors;
  int32_t num_w13_tensors;  // spans rows [0, num_w13_tensors) are W13, the rest W2
  int32_t num_slots;
  int32_t k;
};

// Dispatch-window stage of `layer`: runs after the layer's router, before its GEMMs. The exact slots
// are this rank's primaries without a replica that its own real rows route to: the touch balance
// moves only replicated experts, so this rank computes each of them in this call. Every CTA derives
// the same list (ascending slot id, minus the combine stage's slots) and the same byte segments: W13
// of every listed slot first, then W2, up to the budget; it stops issuing at the deadline.
__global__ void __launch_bounds__(kThreads) own_row_stage_kernel(const OwnRowParams __grid_constant__ p) {
  __shared__ int64_t seg_addr[kMaxOwnSegs];
  __shared__ int64_t seg_bytes[kMaxOwnSegs];
  __shared__ int64_t seg_first[kMaxOwnSegs + 1];
  __shared__ int s_num_segs;
  __shared__ uint64_t s_start;
  __shared__ unsigned long long s_mask;

  if (threadIdx.x == 0) {
    s_start = globaltimer_ns();
    s_mask = 0ull;
  }
  __syncthreads();
  if (toggle_mode(s_start, p.toggle_period_ns, p.toggle_offset_ns) != kModeBoth) return;

  int64_t rows = p.num_rows;
  if (p.real_rows != nullptr) {
    const int64_t r = p.real_rows[p.row_rank];
    if (r < rows) rows = r < 0 ? 0 : r;
  }
  const int64_t num_ids = rows * p.top_k;
  const int32_t first_exact = p.ep_size - 1;
  unsigned long long mine = 0ull;
  for (int64_t i = threadIdx.x; i < num_ids; i += blockDim.x) {
    const int32_t e = p.ids[i];
    if (e < 0) continue;
    const int32_t home = e / p.num_local_primary;
    const int32_t c = e - home * p.num_local_primary;
    if (home == p.ep_rank && c >= first_exact && c < p.num_slots) mine |= 1ull << c;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mine |= __shfl_xor_sync(0xffffffffu, mine, o);
  if ((threadIdx.x & 31) == 0 && mine != 0ull) atomicOr(&s_mask, mine);
  __syncthreads();

  if (threadIdx.x == 0) {
    unsigned long long mask = s_mask;
    const int found = __popcll(mask);
    const int32_t* combine = p.staged + p.layer * p.k;
    for (int j = 0; j < p.k; ++j) {
      const int32_t s = combine[j];
      if (s >= 0 && s < p.num_slots) mask &= ~(1ull << s);
    }
    int slots[kMaxOwnSlots];
    int num_listed = 0;
    while (mask != 0ull && num_listed < kMaxOwnSlots) {
      slots[num_listed++] = __ffsll(static_cast<long long>(mask)) - 1;
      mask &= mask - 1ull;
    }
    const int64_t* layer_spans = p.spans + static_cast<int64_t>(p.layer) * p.num_tensors * 2;
    int n = 0;
    int staged_slots = 0;
    int64_t left = p.budget_bytes;
    int64_t chunks = 0;
    for (int pass = 0; pass < 2 && left > 0; ++pass) {
      const int t_begin = pass == 0 ? 0 : p.num_w13_tensors;
      const int t_end = pass == 0 ? p.num_w13_tensors : p.num_tensors;
      for (int j = 0; j < num_listed && left > 0; ++j) {
        bool any = false;
        for (int t = t_begin; t < t_end && left > 0; ++t) {
          const int64_t* row = layer_spans + 2 * t;
          const int64_t per_slot = row[1];
          const int64_t take = per_slot < left ? per_slot : left;
          seg_addr[n] = row[0] + static_cast<int64_t>(slots[j]) * per_slot;
          seg_bytes[n] = take;
          seg_first[n] = chunks;
          chunks += (take + kChunkBytes - 1) / kChunkBytes;
          left -= take;
          ++n;
          any = true;
        }
        if (pass == 0 && any) ++staged_slots;
      }
    }
    seg_first[n] = chunks;
    s_num_segs = n;
    if (blockIdx.x == 0) {
      if (p.plan_out != nullptr) {
        p.plan_out[0] = n;
        for (int i = 0; i < n; ++i) {
          p.plan_out[1 + 2 * i] = seg_addr[i];
          p.plan_out[2 + 2 * i] = seg_bytes[i];
        }
      }
      atomicAdd(p.stats + 7, 1ull);
      atomicAdd(p.stats + 8, static_cast<unsigned long long>(p.budget_bytes - left));
      atomicAdd(p.stats + 10, static_cast<unsigned long long>(found));
      atomicAdd(p.stats + 11, static_cast<unsigned long long>(staged_slots));
    }
  }
  __syncthreads();
  const int n = s_num_segs;
  const int64_t total = seg_first[n];
  const uint64_t start = s_start;
  int64_t issued = 0;
  uint64_t policy = 0;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
  uint32_t acc = 0;
  for (int64_t c = blockIdx.x; c < total; c += gridDim.x) {
    // Past the deadline the layer's GEMMs are about to read these lines themselves.
    if (globaltimer_ns() - start > static_cast<uint64_t>(p.deadline_ns)) break;
    const int seg = find_segment(seg_first, n, c);
    const int64_t off0 = (c - seg_first[seg]) * kChunkBytes;
    const int64_t rest = seg_bytes[seg] - off0;
    const int64_t len = rest < static_cast<int64_t>(kChunkBytes) ? rest : static_cast<int64_t>(kChunkBytes);
    touch_range(static_cast<uint64_t>(seg_addr[seg] + off0), len, policy, acc);
    issued += len;
  }
  if (acc == 0x9E3779B9u) atomicAdd(p.stats + 6, 1ull);
  if (threadIdx.x == 0 && issued > 0) atomicAdd(p.stats + 9, static_cast<unsigned long long>(issued));
}

__global__ void read_globaltimer_kernel(int64_t* out) {
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = static_cast<int64_t>(globaltimer_ns());
}

}  // namespace moe_l2_stage

struct MoeL2StageKernel {
  static void run(
      tvm::ffi::TensorView spans,
      tvm::ffi::TensorView predicted,
      tvm::ffi::TensorView staged,
      tvm::ffi::TensorView touched,
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView stats,
      int64_t record_layer,
      int64_t stage_layer,
      int64_t demote_layer,
      int64_t budget_bytes,
      int64_t deadline_ns,
      int64_t num_slots,
      int64_t num_blocks,
      bool touch,
      int64_t toggle_period_ns,
      int64_t toggle_offset_ns) {
    using namespace host;
    using namespace moe_l2_stage;
    RuntimeCheck(spans.ndim() == 3 && spans.size(2) == 2, "spans must be [layers, tensors, 2]");
    const int64_t layers = spans.size(0);
    const int64_t tensors = spans.size(1);
    RuntimeCheck(tensors >= 1 && tensors <= kMaxTensors, "1..8 weight tensors per slot");
    RuntimeCheck(predicted.ndim() == 2 && predicted.size(0) == layers, "predicted must be [layers, k]");
    const int64_t k = predicted.size(1);
    RuntimeCheck(k >= 1 && k <= kMaxK, "1..8 staged slots per layer");
    RuntimeCheck(staged.ndim() == 2 && staged.size(0) == layers && staged.size(1) == k, "staged must be [layers, k]");
    RuntimeCheck(touched.numel() == layers, "touched must be [layers]");
    RuntimeCheck(stats.numel() >= kNumStats, "stats needs 15 counters");
    RuntimeCheck(num_slots >= 1 && num_slots <= kMaxSlots, "1..64 local slots");
    RuntimeCheck(record_layer < layers && stage_layer < layers && demote_layer < layers, "layer out of range");
    RuntimeCheck(record_layer < 0 || record_layer != stage_layer, "a layer cannot be recorded and staged at once");
    RuntimeCheck(demote_layer < 0 || demote_layer != stage_layer, "a layer cannot be demoted and staged at once");
    RuntimeCheck(num_blocks >= 1, "num_blocks must be positive");
    Params p;
    p.spans = static_cast<const int64_t*>(spans.data_ptr());
    p.predicted = static_cast<int32_t*>(predicted.data_ptr());
    p.staged = static_cast<int32_t*>(staged.data_ptr());
    p.touched = static_cast<int64_t*>(touched.data_ptr());
    p.ids = static_cast<const int32_t*>(ids.data_ptr());
    p.stats = static_cast<unsigned long long*>(stats.data_ptr());
    p.budget_bytes = budget_bytes;
    p.deadline_ns = deadline_ns;
    p.num_ids = static_cast<int32_t>(ids.numel());
    p.record_layer = static_cast<int32_t>(record_layer);
    p.stage_layer = static_cast<int32_t>(stage_layer);
    p.demote_layer = static_cast<int32_t>(demote_layer);
    p.num_tensors = static_cast<int32_t>(tensors);
    p.num_slots = static_cast<int32_t>(num_slots);
    p.k = static_cast<int32_t>(k);
    p.touch = touch ? 1 : 0;
    p.toggle_period_ns = toggle_period_ns;
    p.toggle_offset_ns = toggle_offset_ns;
    LaunchKernel(dim3(static_cast<uint32_t>(num_blocks)), dim3(kThreads), spans.device())(stage_kernel, p);
  }
};

struct MoeL2OwnRowStageKernel {
  static void run(
      tvm::ffi::TensorView spans,
      tvm::ffi::TensorView staged,
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView stats,
      int64_t real_rows,
      int64_t layer,
      int64_t row_rank,
      int64_t ep_rank,
      int64_t ep_size,
      int64_t num_local_primary,
      int64_t num_w13_tensors,
      int64_t num_slots,
      int64_t budget_bytes,
      int64_t deadline_ns,
      int64_t toggle_period_ns,
      int64_t toggle_offset_ns,
      int64_t num_blocks,
      int64_t plan_out) {
    using namespace host;
    using namespace moe_l2_stage;
    RuntimeCheck(spans.ndim() == 3 && spans.size(2) == 2, "spans must be [layers, tensors, 2]");
    const int64_t layers = spans.size(0);
    const int64_t tensors = spans.size(1);
    RuntimeCheck(tensors >= 1 && tensors <= kMaxTensors, "1..8 weight tensors per slot");
    RuntimeCheck(num_w13_tensors >= 0 && num_w13_tensors <= tensors, "num_w13_tensors out of range");
    RuntimeCheck(staged.ndim() == 2 && staged.size(0) == layers, "staged must be [layers, k]");
    RuntimeCheck(ids.ndim() == 2, "ids must be [rows, top_k]");
    RuntimeCheck(stats.numel() >= kNumStats, "stats needs 15 counters");
    RuntimeCheck(num_slots >= 1 && num_slots <= kMaxSlots, "1..64 local slots");
    RuntimeCheck(layer >= 0 && layer < layers, "layer out of range");
    RuntimeCheck(ep_size >= 1 && num_local_primary >= 1 && ep_rank >= 0 && ep_rank < ep_size, "bad ring");
    RuntimeCheck(num_blocks >= 1, "num_blocks must be positive");
    OwnRowParams p;
    p.spans = static_cast<const int64_t*>(spans.data_ptr());
    p.staged = static_cast<const int32_t*>(staged.data_ptr());
    p.ids = static_cast<const int32_t*>(ids.data_ptr());
    p.real_rows = reinterpret_cast<const int64_t*>(real_rows);
    p.stats = static_cast<unsigned long long*>(stats.data_ptr());
    p.plan_out = reinterpret_cast<int64_t*>(plan_out);
    p.budget_bytes = budget_bytes;
    p.deadline_ns = deadline_ns;
    p.toggle_period_ns = toggle_period_ns;
    p.toggle_offset_ns = toggle_offset_ns;
    p.num_rows = static_cast<int32_t>(ids.size(0));
    p.top_k = static_cast<int32_t>(ids.size(1));
    p.row_rank = static_cast<int32_t>(row_rank);
    p.ep_rank = static_cast<int32_t>(ep_rank);
    p.ep_size = static_cast<int32_t>(ep_size);
    p.num_local_primary = static_cast<int32_t>(num_local_primary);
    p.layer = static_cast<int32_t>(layer);
    p.num_tensors = static_cast<int32_t>(tensors);
    p.num_w13_tensors = static_cast<int32_t>(num_w13_tensors);
    p.num_slots = static_cast<int32_t>(num_slots);
    p.k = static_cast<int32_t>(staged.size(1));
    LaunchKernel(dim3(static_cast<uint32_t>(num_blocks)), dim3(kThreads), spans.device())(own_row_stage_kernel, p);
  }
};

struct MoeL2GlobalTimerKernel {
  static void run(tvm::ffi::TensorView out) {
    using namespace host;
    RuntimeCheck(out.numel() >= 1, "out needs one int64");
    LaunchKernel(dim3(1), dim3(32), out.device())(
        moe_l2_stage::read_globaltimer_kernel, static_cast<int64_t*>(out.data_ptr()));
  }
};

}  // namespace sglang
