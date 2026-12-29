# SPDX-License-Identifier: Apache-2.0
"""Global-to-local MoE expert ids that also drop DP-attention MAX_LEN pad rows."""

from typing import Optional

import torch
import triton
import triton.language as tl

# Measured on A6000 (sm_86): one CTA per 1024 ids keeps a 3072x6 map at a single
# wave; arbitrary beyond that, the op is launch-bound at decode sizes.
_BLOCK = 1024


@triton.jit(do_not_specialize=["numel", "num_experts", "slot_rows"])
def _dp_pad_local_ids_kernel(
    ids_ptr,
    mapping_ptr,
    real_rows_ptr,
    out_ptr,
    numel,
    num_experts,
    slot_rows,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_REAL_ROWS: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_bounds = offs < numel
    ids = tl.load(ids_ptr + offs, mask=in_bounds, other=-1)
    keep = in_bounds & (ids >= 0) & (ids < num_experts)
    if HAS_REAL_ROWS:
        row = offs // TOPK
        slot = row // slot_rows
        real_rows = tl.load(real_rows_ptr + slot, mask=in_bounds, other=0)
        keep = keep & ((row - slot * slot_rows) < real_rows)
    local_ids = tl.load(mapping_ptr + ids, mask=keep, other=-1)
    tl.store(out_ptr + offs, local_ids, mask=in_bounds)


def map_local_topk_ids(
    topk_ids: torch.Tensor,
    local_expert_mapping: torch.Tensor,
    dp_real_rows: Optional[torch.Tensor] = None,
    dp_slot_rows: int = 0,
) -> torch.Tensor:
    """Local expert slots of ``topk_ids``; ``-1`` marks a dropped route.

    Coverage: CUDA; contiguous 2-D int32/int64 ``topk_ids``; contiguous 1-D int32
    ``local_expert_mapping`` (``-1`` for experts another EP rank holds). Negative and
    out-of-range ids map to ``-1``. With ``dp_real_rows`` (``[num_slots]`` int32/int64
    on device), ``topk_ids`` must have ``num_slots * dp_slot_rows`` rows, and row ``i``
    maps to ``-1`` unless ``i % dp_slot_rows < dp_real_rows[i // dp_slot_rows]``. The
    counts are read on device, so a captured graph follows writes made before each
    replay. Returns a new int32 tensor shaped like ``topk_ids``.
    """
    if (
        topk_ids.dim() != 2
        or not topk_ids.is_cuda
        or not topk_ids.is_contiguous()
        or topk_ids.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(
            "map_local_topk_ids needs contiguous 2-D int32/int64 CUDA topk_ids, got "
            f"{topk_ids.dtype} {tuple(topk_ids.shape)} on {topk_ids.device}"
        )
    if (
        local_expert_mapping.dim() != 1
        or local_expert_mapping.dtype != torch.int32
        or not local_expert_mapping.is_contiguous()
        or local_expert_mapping.device != topk_ids.device
    ):
        raise ValueError(
            "map_local_topk_ids needs a contiguous 1-D int32 mapping on the ids' device"
        )
    num_rows, topk = topk_ids.shape
    has_real_rows = dp_real_rows is not None
    if has_real_rows and (
        dp_slot_rows <= 0
        or dp_real_rows.dim() != 1
        or dp_real_rows.dtype not in (torch.int32, torch.int64)
        or dp_real_rows.device != topk_ids.device
        or num_rows != dp_real_rows.numel() * dp_slot_rows
    ):
        raise ValueError(
            f"{num_rows} rows do not split into DP slots of {dp_slot_rows} rows "
            f"counted by a {tuple(dp_real_rows.shape)} {dp_real_rows.dtype} tensor"
        )
    out = torch.empty_like(topk_ids, dtype=torch.int32)
    numel = out.numel()
    if numel == 0:
        return out
    _dp_pad_local_ids_kernel[(triton.cdiv(numel, _BLOCK),)](
        topk_ids,
        local_expert_mapping,
        dp_real_rows if has_real_rows else local_expert_mapping,
        out,
        numel,
        local_expert_mapping.numel(),
        dp_slot_rows if has_real_rows else 1,
        TOPK=topk,
        BLOCK=_BLOCK,
        HAS_REAL_ROWS=has_real_rows,
        num_warps=4,
    )
    return out
