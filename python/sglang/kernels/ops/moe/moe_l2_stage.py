"""CUDA JIT staging of predicted hot routed experts into persisting L2 lines.

One launch per MoE layer, on a side stream during the previous layer's combine: it records which local
slots the previous layer computed (its top-k by routed rows becomes that layer's prediction for the next
step) and issues ``prefetch.global.L2::evict_last`` for the predicted slots of the staged layer, up to a
byte budget and a deadline. SM80+ (``applypriority`` / ``prefetch.global.L2::evict_last``); any expert
layout whose slot ``s`` of a tensor is the contiguous bytes ``[base + s * per_slot, base + (s + 1) *
per_slot)``. A prefetch returns no data, so the staged layer's outputs do not depend on this op.

``moe_l2_own_row_stage`` is the dispatch-window companion: launched after a ring layer's router, it
stages the local slots this rank's own real rows route to that only this rank holds (exact, not
predicted), W13 before W2, minus the slots the combine stage already staged for the call.
"""

from __future__ import annotations

import ctypes
import glob
import os
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Must match moe_l2_stage::kNumStats: recorded calls, staged slots checked, hits,
# planned bytes, issued bytes, stage calls, scratch; dispatch-window stage calls, planned bytes,
# issued bytes, exact slots found, slots staged; combine-stage calls per toggle mode (off, A, AB).
MOE_L2_STAGE_NUM_STATS = 15
MOE_L2_STAGE_MAX_SLOTS = 64
MOE_L2_STAGE_MAX_K = 8
MOE_L2_STAGE_MAX_TENSORS = 8
MOE_L2_STAGE_MAX_OWN_SLOTS = 16
MOE_L2_STAGE_MAX_OWN_SEGS = MOE_L2_STAGE_MAX_OWN_SLOTS * MOE_L2_STAGE_MAX_TENSORS


@cache_once
def _moe_l2_stage_module() -> Module:
    return load_jit(
        "moe_l2_stage",
        cuda_files=["moe/moe_l2_stage.cuh"],
        cuda_wrappers=[
            ("run", "MoeL2StageKernel::run"),
            ("run_own_row", "MoeL2OwnRowStageKernel::run"),
            ("read_globaltimer", "MoeL2GlobalTimerKernel::run"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def moe_l2_stage(
    *,
    spans: torch.Tensor,
    predicted: torch.Tensor,
    staged: torch.Tensor,
    touched: torch.Tensor,
    ids: torch.Tensor,
    stats: torch.Tensor,
    record_layer: int,
    stage_layer: int,
    demote_layer: int,
    budget_bytes: int,
    deadline_ns: int,
    num_slots: int,
    num_blocks: int,
    touch: bool = False,
    toggle_period_ns: int = 0,
    toggle_offset_ns: int = 0,
) -> None:
    """``spans`` int64 [layers, tensors, 2] (slot 0 address, bytes per slot); ``predicted`` / ``staged``
    int32 [layers, k]; ``touched`` int64 [layers]; ``ids`` int32 local slots of ``record_layer``'s routes
    (< 0: elsewhere; empty: no record); ``stats`` int64 [7]. A layer index < 0 skips that part.
    ``touch``: stage with evict_last loads instead of prefetch hints, which the memory system may drop.
    ``toggle_period_ns`` > 0 (dev A/B): windows of host time cycle off -> stage -> stage; off skips the
    stage (the record still runs)."""
    if ids.dtype != torch.int32 or not ids.is_contiguous():
        raise ValueError("ids must be contiguous int32")
    _moe_l2_stage_module().run(
        spans,
        predicted,
        staged,
        touched,
        ids,
        stats,
        record_layer,
        stage_layer,
        demote_layer,
        budget_bytes,
        deadline_ns,
        num_slots,
        num_blocks,
        touch,
        toggle_period_ns,
        toggle_offset_ns,
    )


def moe_l2_own_row_stage(
    *,
    spans: torch.Tensor,
    staged: torch.Tensor,
    ids: torch.Tensor,
    stats: torch.Tensor,
    real_rows: Optional[torch.Tensor],
    layer: int,
    row_rank: int,
    ep_rank: int,
    ep_size: int,
    num_local_primary: int,
    num_w13_tensors: int,
    num_slots: int,
    budget_bytes: int,
    deadline_ns: int,
    num_blocks: int,
    toggle_period_ns: int = 0,
    toggle_offset_ns: int = 0,
    plan_out: Optional[torch.Tensor] = None,
) -> None:
    """``ids`` int32 [rows, top_k] global expert ids of this rank's own rows; ``real_rows`` int64
    [dp ranks] real rows per DP slot (row ``row_rank`` is this rank's; None: every row is real).
    Ring layout: rank ``ep_rank`` holds primaries ``ep_rank * num_local_primary + c`` at slot ``c``, and
    ``c < ep_size - 1`` also has a replica elsewhere. ``toggle_period_ns`` > 0: runs only in the third
    window of each cycle (off -> combine stage -> both). ``plan_out`` (tests): int64
    [1 + 2 * MOE_L2_STAGE_MAX_OWN_SEGS], receives the segment count and (address, bytes) pairs."""
    if ids.dtype != torch.int32 or not ids.is_contiguous() or ids.dim() != 2:
        raise ValueError("ids must be contiguous int32 [rows, top_k]")
    if real_rows is not None and (real_rows.dtype != torch.int64 or not real_rows.is_cuda):
        raise ValueError("real_rows must be a CUDA int64 tensor")
    _moe_l2_stage_module().run_own_row(
        spans,
        staged,
        ids,
        stats,
        real_rows.data_ptr() if real_rows is not None else 0,
        layer,
        row_rank,
        ep_rank,
        ep_size,
        num_local_primary,
        num_w13_tensors,
        num_slots,
        budget_bytes,
        deadline_ns,
        toggle_period_ns,
        toggle_offset_ns,
        num_blocks,
        plan_out.data_ptr() if plan_out is not None else 0,
    )


def globaltimer_offset_ns(device: torch.device) -> int:
    """This GPU's %globaltimer minus host ``time.time_ns()`` (one launch and sync; not in a capture)."""
    import time

    out = torch.zeros(1, dtype=torch.int64, device=device)
    torch.cuda.synchronize(device)
    best = None
    for _ in range(5):
        t0 = time.time_ns()
        _moe_l2_stage_module().read_globaltimer(out)
        torch.cuda.synchronize(device)
        t1 = time.time_ns()
        if best is None or t1 - t0 < best[0]:
            best = (t1 - t0, int(out.item()) - (t0 + t1) // 2)
    return best[1]


def _cudart() -> Optional[ctypes.CDLL]:
    names = ["libcudart.so.13", "libcudart.so.12", "libcudart.so"]
    names += glob.glob(os.path.join(os.path.dirname(torch.__file__), "lib", "libcudart*.so*"))
    names += glob.glob("/usr/local/cuda*/lib64/libcudart.so*")
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def set_persisting_l2_limit(nbytes: int, device_index: int) -> int:
    """Set aside up to ``nbytes`` of L2 for persisting (evict_last) lines on the current device;
    returns the set-aside in bytes (0 when the runtime or device does not support it)."""
    rt = _cudart()
    if rt is None:
        return 0
    max_bytes = ctypes.c_int(0)
    # cudaDevAttrMaxPersistingL2CacheSize = 108
    if rt.cudaDeviceGetAttribute(ctypes.byref(max_bytes), 108, device_index) != 0:
        return 0
    want = min(nbytes, max_bytes.value)
    if want <= 0:
        return 0
    # cudaLimitPersistingL2CacheSize = 0x06
    if rt.cudaDeviceSetLimit(ctypes.c_int(6), ctypes.c_size_t(want)) != 0:
        return 0
    got = ctypes.c_size_t(0)
    if rt.cudaDeviceGetLimit(ctypes.byref(got), ctypes.c_int(6)) != 0:
        return 0
    return int(got.value)
