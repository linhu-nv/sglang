# SPDX-License-Identifier: Apache-2.0
"""Global-to-local MoE top-k expert ids, dropping DP-attention MAX_LEN pad rows."""

from typing import Optional

import torch
import triton
import triton.language as tl

# Measured on A6000: flat 1.4-1.6 us per call in a graph from 48 to 3072 rows, where
# one program per row took 1.9x longer at 3072 rows.
_BLOCK_ROWS = 64


@triton.jit(do_not_specialize=["num_rows", "num_experts", "dp_slot_rows"])
def _map_local_topk_ids_kernel(
    topk_ids_ptr,
    mapping_ptr,
    dp_real_rows_ptr,
    out_ptr,
    num_rows,
    num_experts,
    dp_slot_rows,
    TOPK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    DROP_DP_PAD: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_K)
    row_ok = rows < num_rows
    tile_ok = row_ok[:, None] & (cols < TOPK)[None, :]
    offs = rows[:, None] * TOPK + cols[None, :]
    ids = tl.load(topk_ids_ptr + offs, mask=tile_ok, other=-1)
    keep = tile_ok & (ids >= 0) & (ids < num_experts)
    if DROP_DP_PAD:
        # Rank r's real rows are [r * dp_slot_rows, r * dp_slot_rows + dp_real_rows[r]).
        slot = rows // dp_slot_rows
        real_rows = tl.load(dp_real_rows_ptr + slot, mask=row_ok, other=0)
        keep = keep & ((rows - slot * dp_slot_rows) < real_rows)[:, None]
    local = tl.load(mapping_ptr + ids, mask=keep, other=-1)
    tl.store(out_ptr + offs, local, mask=tile_ok)


def map_local_topk_ids(
    topk_ids: torch.Tensor,
    local_expert_mapping: torch.Tensor,
    dp_real_rows: Optional[torch.Tensor] = None,
    dp_slot_rows: int = 0,
) -> torch.Tensor:
    """Map ``[rows, topk]`` global expert ids through ``local_expert_mapping``.

    Coverage: CUDA, contiguous int32/int64 ``topk_ids`` and a contiguous 1-D int32
    mapping (``-1`` for experts held by another EP rank). Negative or out-of-range
    ids map to ``-1``. Given ``dp_real_rows`` (``[num_slots]`` int32/int64 counts on
    device) and ``dp_slot_rows``, ``rows`` must equal ``num_slots * dp_slot_rows``
    and row ``i`` becomes all ``-1`` unless
    ``i % dp_slot_rows < dp_real_rows[i // dp_slot_rows]``. The counts are read on
    device, so a captured graph follows writes made to them before each replay.
    Returns a new tensor with the mapping's dtype.
    """
    if (
        topk_ids.dim() != 2
        or not topk_ids.is_cuda
        or not topk_ids.is_contiguous()
        or topk_ids.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(
            "map_local_topk_ids expects contiguous 2-D int32/int64 CUDA topk_ids, "
            f"got {topk_ids.dtype} {tuple(topk_ids.shape)} on {topk_ids.device}"
        )
    if (
        local_expert_mapping.dim() != 1
        or local_expert_mapping.dtype != torch.int32
        or not local_expert_mapping.is_contiguous()
        or local_expert_mapping.device != topk_ids.device
    ):
        raise ValueError("map_local_topk_ids expects a contiguous 1-D int32 mapping")
    num_rows, topk = topk_ids.shape
    out = torch.empty(
        (num_rows, topk), dtype=local_expert_mapping.dtype, device=topk_ids.device
    )
    if out.numel() == 0:
        return out
    drop_dp_pad = dp_real_rows is not None
    if drop_dp_pad and (
        dp_slot_rows <= 0
        or dp_real_rows.dim() != 1
        or dp_real_rows.dtype not in (torch.int32, torch.int64)
        or dp_real_rows.device != topk_ids.device
        or num_rows != dp_real_rows.numel() * dp_slot_rows
    ):
        raise ValueError(
            f"{num_rows} rows do not split into {dp_real_rows.numel()} DP slots "
            f"of {dp_slot_rows} rows"
        )
    _map_local_topk_ids_kernel[(triton.cdiv(num_rows, _BLOCK_ROWS),)](
        topk_ids,
        local_expert_mapping,
        dp_real_rows if drop_dp_pad else local_expert_mapping,
        out,
        num_rows,
        local_expert_mapping.numel(),
        dp_slot_rows if drop_dp_pad else 1,
        TOPK=topk,
        BLOCK_K=triton.next_power_of_2(topk),
        BLOCK_ROWS=_BLOCK_ROWS,
        DROP_DP_PAD=drop_dp_pad,
        num_warps=4,
    )
    return out
