# SPDX-License-Identifier: Apache-2.0
"""Replica-balanced global -> local MoE top-k expert ids for EP4 without an a2a backend.

Every EP rank runs this on the same ``topk_ids`` and reaches the same per-step
choice of which copy computes each replicated expert, so each (row, k) is computed
by exactly one rank. The choice balances the number of distinct experts per rank,
which bounds the routed-MoE time of the slowest rank at small decode batches.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

EP_SIZE = 4
# Unordered rank pairs (a, b), a < b; class code of pair p is EP_SIZE + p.
RANK_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
# Coordinate-descent passes over the pair splits. Three reach the exact min-max
# within 0.02 experts on simulated top-6 / 384 routing at 6-48 rows.
NUM_PASSES = 3
_BLOCK = 1024
_NUM_WARPS = 4


@triton.jit
def _resplit(load_a, load_b, count, take_a):
    # Re-split one pair's present experts so that ranks a and b end as even as possible.
    base_a = load_a - take_a
    base_b = load_b - (count - take_a)
    diff = tl.minimum(tl.maximum(base_b + count - base_a, 0), 2 * count)
    take_a = (diff + 1) // 2
    return base_a + take_a, base_b + count - take_a, take_a


@triton.jit
def _keep_mask(
    dp_real_rows_ptr,
    offs,
    total,
    dp_slot_rows,
    TOPK: tl.constexpr,
    DROP_DP_PAD: tl.constexpr,
):
    keep = offs < total
    if DROP_DP_PAD:
        # Rank r's real rows are [r * dp_slot_rows, r * dp_slot_rows + dp_real_rows[r]).
        rows = offs // TOPK
        slot = rows // dp_slot_rows
        real_rows = tl.load(dp_real_rows_ptr + slot, mask=keep, other=0)
        keep = keep & ((rows - slot * dp_slot_rows) < real_rows)
    return keep


@triton.jit(do_not_specialize=["num_rows", "dp_slot_rows", "ep_rank", "slots_per_rank"])
def _map_balanced_topk_ids_kernel(
    topk_ids_ptr,
    table_ptr,
    dp_real_rows_ptr,
    scratch_ptr,
    out_ptr,
    num_rows,
    dp_slot_rows,
    ep_rank,
    slots_per_rank,
    TOPK: tl.constexpr,
    E_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_PASSES: tl.constexpr,
    DROP_DP_PAD: tl.constexpr,
):
    e = tl.arange(0, E_PAD)
    total = num_rows * TOPK
    cls = tl.load(table_ptr + e)
    slot_lo = tl.load(table_ptr + E_PAD + e)
    slot_hi = tl.load(table_ptr + 2 * E_PAD + e)
    # scratch[0:E_PAD] = presence flags, zero on entry and on exit;
    # scratch[E_PAD:2*E_PAD] = this rank's local slot per expert.
    offs0 = tl.arange(0, BLOCK)
    keep0 = _keep_mask(dp_real_rows_ptr, offs0, total, dp_slot_rows, TOPK, DROP_DP_PAD)
    ids0 = tl.load(topk_ids_ptr + offs0, mask=offs0 < total, other=-1).to(tl.int32)
    keep0 = keep0 & (ids0 >= 0) & (ids0 < E_PAD)
    tl.store(scratch_ptr + ids0, tl.full([BLOCK], 1, tl.int32), mask=keep0)
    for start in range(BLOCK, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        ids = tl.load(topk_ids_ptr + offs, mask=offs < total, other=-1).to(tl.int32)
        keep = _keep_mask(
            dp_real_rows_ptr, offs, total, dp_slot_rows, TOPK, DROP_DP_PAD
        )
        keep = keep & (ids >= 0) & (ids < E_PAD)
        tl.store(scratch_ptr + ids, tl.full([BLOCK], 1, tl.int32), mask=keep)
    tl.debug_barrier()

    present = tl.load(scratch_ptr + e) > 0
    # Per-class counts travel packed in 9-bit fields of one int64 (counts <= 384):
    # codes 0-3 = single copy on that rank, 4-9 = pair RANK_PAIRS[code - 4].
    is_pair = cls >= 4
    is_single = (cls >= 0) & (cls < 4)
    shift = (tl.where(is_pair, cls - 4, tl.where(is_single, cls, 0)) * 9).to(tl.int64)
    unit = tl.full([E_PAD], 1, tl.int64) << shift
    pair_bits = tl.where(present & is_pair, unit, 0)
    single_bits = tl.where(present & is_single, unit, 0)
    single_tot = tl.sum(single_bits, axis=0)
    pair_tot = tl.sum(pair_bits, axis=0)
    # Rank of each present pair expert among the present experts of its own class.
    pos = ((tl.cumsum(pair_bits, axis=0) >> shift) & 511) - 1

    l0 = (single_tot & 511).to(tl.int32)
    l1 = ((single_tot >> 9) & 511).to(tl.int32)
    l2 = ((single_tot >> 18) & 511).to(tl.int32)
    l3 = ((single_tot >> 27) & 511).to(tl.int32)
    c01 = (pair_tot & 511).to(tl.int32)
    c02 = ((pair_tot >> 9) & 511).to(tl.int32)
    c03 = ((pair_tot >> 18) & 511).to(tl.int32)
    c12 = ((pair_tot >> 27) & 511).to(tl.int32)
    c13 = ((pair_tot >> 36) & 511).to(tl.int32)
    c23 = ((pair_tot >> 45) & 511).to(tl.int32)
    # Start with every pair expert on the pair's higher rank.
    l1 = l1 + c01
    l2 = l2 + c02 + c12
    l3 = l3 + c03 + c13 + c23
    t01 = c01 * 0
    t02 = t01
    t03 = t01
    t12 = t01
    t13 = t01
    t23 = t01
    for _ in tl.static_range(NUM_PASSES):
        l0, l1, t01 = _resplit(l0, l1, c01, t01)
        l0, l2, t02 = _resplit(l0, l2, c02, t02)
        l0, l3, t03 = _resplit(l0, l3, c03, t03)
        l1, l2, t12 = _resplit(l1, l2, c12, t12)
        l1, l3, t13 = _resplit(l1, l3, c13, t13)
        l2, l3, t23 = _resplit(l2, l3, c23, t23)
    take_packed = (
        t01.to(tl.int64)
        | (t02.to(tl.int64) << 9)
        | (t03.to(tl.int64) << 18)
        | (t12.to(tl.int64) << 27)
        | (t13.to(tl.int64) << 36)
        | (t23.to(tl.int64) << 45)
    )
    take_lo = (take_packed >> shift) & 511
    # The first take_lo present experts of a pair class (ascending id) go to rank a.
    chosen = tl.where(is_pair & (pos >= take_lo), slot_hi, slot_lo)
    rank_lo = ep_rank * slots_per_rank
    mine = present & (chosen >= rank_lo) & (chosen < rank_lo + slots_per_rank)
    tl.store(scratch_ptr + E_PAD + e, tl.where(mine, chosen - rank_lo, -1))
    tl.debug_barrier()
    tl.store(scratch_ptr + e, tl.zeros([E_PAD], tl.int32))

    tl.store(
        out_ptr + offs0,
        tl.load(scratch_ptr + E_PAD + ids0, mask=keep0, other=-1),
        mask=offs0 < total,
    )
    for start in range(BLOCK, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        ids = tl.load(topk_ids_ptr + offs, mask=offs < total, other=-1).to(tl.int32)
        keep = _keep_mask(
            dp_real_rows_ptr, offs, total, dp_slot_rows, TOPK, DROP_DP_PAD
        )
        keep = keep & (ids >= 0) & (ids < E_PAD)
        local = tl.load(scratch_ptr + E_PAD + ids, mask=keep, other=-1)
        tl.store(out_ptr + offs, local, mask=offs < total)


def build_balanced_replica_table(
    logical_to_all_physical: torch.Tensor,
    slots_per_rank: int,
    device: torch.device,
) -> torch.Tensor:
    """int32 ``[3, E_PAD]`` (class code, slot on the lower rank, slot on the higher
    rank or -1) from one layer's ``[num_logical, X]`` physical map (-1 padded).

    Every logical expert must have one copy, or two copies on different ranks.
    """
    rows = logical_to_all_physical.cpu().tolist()
    num_experts = len(rows)
    e_pad = triton.next_power_of_2(num_experts)
    if e_pad > 512:
        raise ValueError(f"{num_experts} experts overflow the kernel's 9-bit counts")
    table = torch.full((3, e_pad), -1, dtype=torch.int32)
    for expert, physical in enumerate(rows):
        copies = sorted({p for p in physical if p >= 0})
        ranks = [p // slots_per_rank for p in copies]
        if not copies or len(copies) > 2 or max(ranks) >= EP_SIZE:
            raise ValueError(
                f"expert {expert}: balanced replicas need 1-2 copies on "
                f"{EP_SIZE} EP ranks, got physical slots {copies}"
            )
        if len(copies) == 1:
            table[0, expert] = ranks[0]
            table[1, expert] = copies[0]
            continue
        if ranks[0] == ranks[1]:
            raise ValueError(f"expert {expert}: both copies on EP rank {ranks[0]}")
        table[0, expert] = EP_SIZE + RANK_PAIRS.index((ranks[0], ranks[1]))
        table[1, expert] = copies[0]
        table[2, expert] = copies[1]
    return table.to(device)


def map_balanced_topk_ids(
    topk_ids: torch.Tensor,
    replica_table: torch.Tensor,
    scratch: torch.Tensor,
    ep_rank: int,
    slots_per_rank: int,
    dp_real_rows: Optional[torch.Tensor] = None,
    dp_slot_rows: int = 0,
) -> torch.Tensor:
    """Map ``[rows, topk]`` logical expert ids to this rank's local slots, ``-1`` for
    ids computed on another rank, invalid ids and dropped DP pad rows.

    Coverage: CUDA, EP size 4, contiguous int32/int64 ``topk_ids``, a
    ``build_balanced_replica_table`` table and an int32 ``[2, E_PAD]`` scratch
    buffer that no concurrent call shares. One CTA; no host sync, so it can be
    captured in a CUDA graph. ``dp_real_rows`` / ``dp_slot_rows`` follow
    ``map_local_topk_ids``. ``scratch`` must be zero-filled when allocated; every
    call leaves its presence half zeroed again. Returns a new int32 tensor.
    """
    if (
        topk_ids.dim() != 2
        or not topk_ids.is_cuda
        or not topk_ids.is_contiguous()
        or topk_ids.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(
            "map_balanced_topk_ids expects contiguous 2-D int32/int64 CUDA topk_ids, "
            f"got {topk_ids.dtype} {tuple(topk_ids.shape)} on {topk_ids.device}"
        )
    e_pad = replica_table.shape[1]
    if (
        replica_table.dim() != 2
        or replica_table.shape[0] != 3
        or replica_table.dtype != torch.int32
        or not replica_table.is_contiguous()
        or scratch.dtype != torch.int32
        or scratch.numel() != 2 * e_pad
        or replica_table.device != topk_ids.device
        or scratch.device != topk_ids.device
    ):
        raise ValueError("map_balanced_topk_ids: bad replica table or scratch buffer")
    num_rows, topk = topk_ids.shape
    out = torch.empty((num_rows, topk), dtype=torch.int32, device=topk_ids.device)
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
    _map_balanced_topk_ids_kernel[(1,)](
        topk_ids,
        replica_table,
        dp_real_rows if drop_dp_pad else replica_table,
        scratch,
        out,
        num_rows,
        dp_slot_rows if drop_dp_pad else 1,
        ep_rank,
        slots_per_rank,
        TOPK=topk,
        E_PAD=e_pad,
        BLOCK=_BLOCK,
        NUM_PASSES=NUM_PASSES,
        DROP_DP_PAD=drop_dp_pad,
        num_warps=_NUM_WARPS,
    )
    return out
