# SPDX-License-Identifier: Apache-2.0
"""Touch-balanced EP placement over ring replicas, fused with the DP pad-row drop
and the logical-to-local expert id map.

Layout (``EP`` ranks, ``LOCAL`` primary experts each): rank ``p`` holds logical
experts ``p * LOCAL + c`` in local slots ``c < LOCAL``. Its first ``EP - 1``
experts are movable: expert ``p * LOCAL + i`` also lives on rank
``q = (p + i + 1) % EP`` in slot ``LOCAL + (p if p < q else p - 1)``, so every
ordered rank pair ``(p, q)`` shares exactly one movable expert, item ``(p, q)``.

Per call, every rank histograms the same gathered real routes (relaxed atomics into
a per-caller scratch the call re-zeroes), prices
each touched expert as ``TOUCH_COST`` plus ``TILE_COST`` per extra ``TILE_M``-row
tile, and runs up to ``MAX_STEPS`` steps of steepest descent on the sum of squared
rank loads: each step toggles the one item (to its replica holder, or back home)
that lowers it most. The descent is integer-only with a fixed tie order, so every
rank derives the same 64-bit moved-item mask and each real route runs on exactly
one rank. The id map is arithmetic on that mask (no slot table).
"""

from typing import Optional

import torch
import triton
import triton.language as tl

# calls, moved items, sum(EP * max - total) before / after, total cost, touched
# experts, real routes, descent steps.
NUM_TOUCH_BALANCE_STATS = 8
# Ids per register-resident block; larger inputs loop over blocks.
_MAX_SINGLE_BLOCK = 4096
_CHUNK_BLOCK = 2048
# Synthetic request-correlated routing converges
# in ~9 steps at 24 rows per rank and ~11 at 48; arbitrary cap above that.
_MAX_STEPS = 16
# Humming streams an expert's weights once per call: a touched expert costs ~4x an
# extra 16-row M tile of it. Arbitrary ratio, not measured per shape.
_TOUCH_COST = 4
_TILE_COST = 1
_TILE_M = 16
# Costs are clamped so a packed descent key stays exact (9 bits).
_MAX_COST = 511
# Measured on A6000 (sm_86): 8 warps beat 2 and 4 at 192-960 gathered rows.
_NUM_WARPS = 8


@triton.jit
def _route_bins(
    ids_ptr,
    real_rows_ptr,
    offs,
    numel,
    slot_rows,
    TOPK: tl.constexpr,
    EP: tl.constexpr,
    LOCAL: tl.constexpr,
    LOCAL_PAD: tl.constexpr,
    HAS_REAL_ROWS: tl.constexpr,
):
    """Per id: keep mask, home rank, local index, and its histogram bin.

    Bins are [EP, LOCAL_PAD]: column ``c >= EP - 1`` counts primary ``c``; the movable
    expert of item (p, q) counts in column ``LOCAL + q``; dropped ids go to column
    ``LOCAL_PAD - 1`` of rank 0, which no expert uses."""
    in_bounds = offs < numel
    ids = tl.load(ids_ptr + offs, mask=in_bounds, other=-1).to(tl.int32)
    keep = in_bounds & (ids >= 0) & (ids < EP * LOCAL)
    if HAS_REAL_ROWS:
        row = offs // TOPK
        slot = row // slot_rows
        real_rows = tl.load(real_rows_ptr + slot, mask=in_bounds, other=0)
        keep = keep & ((row - slot * slot_rows) < real_rows)
    safe = tl.where(keep, ids, 0)
    home = safe // LOCAL
    local = safe - home * LOCAL
    dst = (home + local + 1) % EP
    col = tl.where(local < EP - 1, LOCAL + dst, local)
    bins = tl.where(keep, home * LOCAL_PAD + col, LOCAL_PAD - 1)
    return keep, in_bounds, home, local, dst, bins


@triton.jit
def _map_routes(
    out_ptr,
    offs,
    keep,
    in_bounds,
    home,
    local,
    dst,
    moved_mask,
    ep_rank,
    EP: tl.constexpr,
    LOCAL: tl.constexpr,
):
    movable = local < EP - 1
    bit = (moved_mask >> (home * EP + dst).to(tl.int64)) & 1
    moved = movable & (bit != 0)
    owner = tl.where(moved, dst, home)
    replica_slot = LOCAL + tl.where(home < dst, home, home - 1)
    slot = tl.where(moved, replica_slot, local)
    tl.store(out_ptr + offs, tl.where(keep & (owner == ep_rank), slot, -1), mask=in_bounds)


@triton.jit(do_not_specialize=["numel", "slot_rows", "ep_rank"])
def _ep_touch_balance_kernel(
    ids_ptr,
    real_rows_ptr,
    counts_ptr,
    out_ptr,
    stats_ptr,
    numel,
    slot_rows,
    ep_rank,
    TOPK: tl.constexpr,
    EP: tl.constexpr,
    LOCAL: tl.constexpr,
    LOCAL_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    SINGLE_CHUNK: tl.constexpr,
    MAX_STEPS: tl.constexpr,
    TILE_M: tl.constexpr,
    TOUCH_COST: tl.constexpr,
    TILE_COST: tl.constexpr,
    MAX_COST: tl.constexpr,
    KEY_SHIFT: tl.constexpr,
    HAS_REAL_ROWS: tl.constexpr,
    HAS_STATS: tl.constexpr,
):
    GROUPS: tl.constexpr = LOCAL_PAD // EP
    ITEM_GROUP: tl.constexpr = LOCAL // EP
    NO_MOVE: tl.constexpr = 1 << 62

    # 1. Real-route histogram: relaxed atomics into counts_ptr ([EP, LOCAL_PAD] int32),
    # all zero on entry and zeroed again below. tl.histogram measured slower here.
    if SINGLE_CHUNK:
        offs = tl.arange(0, BLOCK)
        keep, in_bounds, home, local, dst, bins = _route_bins(
            ids_ptr, real_rows_ptr, offs, numel, slot_rows,
            TOPK, EP, LOCAL, LOCAL_PAD, HAS_REAL_ROWS,
        )
        tl.atomic_add(counts_ptr + bins, 1, mask=keep, sem="relaxed")
    else:
        for start in range(0, numel, BLOCK):
            offs_c = start + tl.arange(0, BLOCK)
            keep_c, _, _, _, _, bins_c = _route_bins(
                ids_ptr, real_rows_ptr, offs_c, numel, slot_rows,
                TOPK, EP, LOCAL, LOCAL_PAD, HAS_REAL_ROWS,
            )
            tl.atomic_add(counts_ptr + bins_c, 1, mask=keep_c, sem="relaxed")
    tl.debug_barrier()

    # 2. Costs: rank loads and the [src, dst] item matrix.
    row2d = tl.arange(0, EP)[:, None]
    col2d = tl.arange(0, LOCAL_PAD)[None, :]
    counts_offs = row2d * LOCAL_PAD + col2d
    counts2d = tl.load(counts_ptr + counts_offs, cache_modifier=".cg")
    tl.debug_barrier()
    counts2d = tl.where(col2d < LOCAL + EP, counts2d, 0)
    tiles = (counts2d + TILE_M - 1) // TILE_M
    cost2d = tl.where(
        counts2d > 0, tl.minimum(TOUCH_COST + (tiles - 1) * TILE_COST, MAX_COST), 0
    )
    load = tl.sum(cost2d, axis=1)
    total = tl.sum(load, axis=0)
    # Column LOCAL + q sits in group ITEM_GROUP, lane q.
    cost3d = tl.reshape(cost2d, [EP, GROUPS, EP])
    grp = tl.arange(0, GROUPS)[None, :, None]
    item_cost = tl.sum(tl.where(grp == ITEM_GROUP, cost3d, 0), axis=1)

    rows = tl.arange(0, EP)[:, None]
    cols = tl.arange(0, EP)[None, :]
    item_idx = rows * EP + cols
    max_before = tl.max(load, axis=0)
    # Stage the [EP, EP] descent inputs through the (already read) scratch and reload
    # them with one index tensor: the loop then runs in a single layout, without the
    # per-step layout conversions that measured ~0.8 us per step on A6000.
    src_load = tl.reshape(load, [EP, 1]) + tl.zeros([EP, EP], dtype=tl.int32)
    tl.store(counts_ptr + item_idx, tl.where(rows == cols, 0, item_cost))
    tl.store(counts_ptr + EP * EP + item_idx, src_load)
    tl.store(counts_ptr + 2 * EP * EP + cols * EP + rows, src_load)
    tl.debug_barrier()
    item_cost = tl.load(counts_ptr + item_idx, cache_modifier=".cg")
    load_p = tl.load(counts_ptr + EP * EP + item_idx, cache_modifier=".cg")
    load_q = tl.load(counts_ptr + 2 * EP * EP + item_idx, cache_modifier=".cg")
    p_of = item_idx // EP
    q_of = item_idx - p_of * EP
    tl.debug_barrier()
    tl.store(counts_ptr + counts_offs, tl.zeros([EP, LOCAL_PAD], dtype=tl.int32))

    # 3. Steepest descent on sum(load^2): toggle the item whose move lowers it most.
    # load_p / load_q hold load[p] / load[q] of item (p, q). Key order: delta, cost,
    # moved, item; integer-only, so every rank agrees.
    moved = tl.zeros([EP, EP], dtype=tl.int32)
    step = tl.full([], 0, tl.int32)
    best = tl.full([], -1, tl.int64)
    while (step < MAX_STEPS) & (best < 0):
        from_load = tl.where(moved != 0, load_q, load_p)
        to_load = tl.where(moved != 0, load_p, load_q)
        delta = item_cost * (item_cost + to_load - from_load)
        key = (
            (delta.to(tl.int64) * (MAX_COST + 1) + item_cost) * (2 * EP * EP)
            + moved * (EP * EP)
            + item_idx
        )
        key = tl.where((item_cost > 0) & (delta < 0), key, NO_MOVE)
        best = tl.min(tl.min(key, axis=1), axis=0)
        if best < 0:
            low = best & (2 * EP * EP - 1)
            idx = low & (EP * EP - 1)
            was_moved = low >= EP * EP
            c = ((best >> KEY_SHIFT) & MAX_COST).to(tl.int32)
            p = idx // EP
            q = idx - p * EP
            src = tl.where(was_moved, q, p)
            dstr = tl.where(was_moved, p, q)
            moved = tl.where(item_idx == idx, 1 - moved, moved)
            load_p = load_p + tl.where(p_of == dstr, c, 0) - tl.where(p_of == src, c, 0)
            load_q = load_q + tl.where(q_of == dstr, c, 0) - tl.where(q_of == src, c, 0)
            step += 1

    item_bit = tl.full([EP, EP], 1, tl.int64) << item_idx.to(tl.int64)
    moved_mask = tl.sum(tl.sum(tl.where(moved != 0, item_bit, 0), axis=1), axis=0)

    # 4. Local slots of every id from the moved mask.
    if SINGLE_CHUNK:
        _map_routes(out_ptr, offs, keep, in_bounds, home, local, dst, moved_mask, ep_rank, EP, LOCAL)
    else:
        for start in range(0, numel, BLOCK):
            offs_c = start + tl.arange(0, BLOCK)
            keep_c, in_bounds_c, home_c, local_c, dst_c, _ = _route_bins(
                ids_ptr, real_rows_ptr, offs_c, numel, slot_rows,
                TOPK, EP, LOCAL, LOCAL_PAD, HAS_REAL_ROWS,
            )
            _map_routes(
                out_ptr, offs_c, keep_c, in_bounds_c, home_c, local_c, dst_c,
                moved_mask, ep_rank, EP, LOCAL,
            )

    if HAS_STATS:
        max_after = tl.max(tl.max(load_p, axis=1), axis=0)
        num_moved = tl.sum(tl.sum(moved, axis=1), axis=0)
        touched = tl.sum(tl.sum((counts2d > 0).to(tl.int32), axis=1), axis=0)
        routes = tl.sum(tl.sum(counts2d, axis=1), axis=0)
        stat_idx = tl.arange(0, 8)
        values = tl.where(stat_idx == 0, 1, 0)
        values = tl.where(stat_idx == 1, num_moved, values)
        values = tl.where(stat_idx == 2, EP * max_before - total, values)
        values = tl.where(stat_idx == 3, EP * max_after - total, values)
        values = tl.where(stat_idx == 4, total, values)
        values = tl.where(stat_idx == 5, touched, values)
        values = tl.where(stat_idx == 6, routes, values)
        values = tl.where(stat_idx == 7, step, values)
        tl.atomic_add(stats_ptr + stat_idx, values.to(tl.int64))


def _local_pad(num_local_primary: int, ep_size: int) -> int:
    # Primaries, then one item column per destination rank.
    return triton.next_power_of_2(num_local_primary + ep_size)


def touch_balance_scratch(
    ep_size: int, num_local_primary: int, device: torch.device
) -> torch.Tensor:
    """Zeroed int32 histogram scratch for one caller of ``ep_touch_balance_local_ids``;
    each call leaves it zero again."""
    numel = ep_size * _local_pad(num_local_primary, ep_size)
    return torch.zeros(numel, dtype=torch.int32, device=device)


def ep_touch_balance_local_ids(
    topk_ids: torch.Tensor,
    *,
    ep_rank: int,
    ep_size: int,
    num_local_primary: int,
    scratch: torch.Tensor,
    stats: Optional[torch.Tensor] = None,
    dp_real_rows: Optional[torch.Tensor] = None,
    dp_slot_rows: int = 0,
) -> torch.Tensor:
    """Local slots of logical ``topk_ids`` under the ring layout; ``-1`` marks a route
    this rank does not run.

    Coverage: CUDA; contiguous 2-D int32/int64 logical ``topk_ids`` in
    ``[0, ep_size * num_local_primary)`` (others map to ``-1``); ``ep_size`` a power
    of two in ``[2, 8]`` with ``num_local_primary`` a multiple of ``ep_size`` and
    at least ``ep_size``. ``scratch`` comes from ``touch_balance_scratch`` and is
    owned by one caller; calls on it must be stream-ordered. ``stats`` (int64,
    ``NUM_TOUCH_BALANCE_STATS``) accumulates on device. ``dp_real_rows`` /
    ``dp_slot_rows`` drop DP pad rows exactly as ``map_local_topk_ids`` does. One
    CTA, no host reads; CUDA-graph safe. Every rank must pass identical
    ``topk_ids`` and counts. Returns a new int32 tensor.
    """
    if (
        topk_ids.dim() != 2
        or not topk_ids.is_cuda
        or not topk_ids.is_contiguous()
        or topk_ids.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(
            "ep_touch_balance_local_ids needs contiguous 2-D int32/int64 CUDA ids, "
            f"got {topk_ids.dtype} {tuple(topk_ids.shape)} on {topk_ids.device}"
        )
    # ep <= 8 keeps the ep * ep item mask in one int64.
    if (
        ep_size < 2
        or ep_size > 8
        or ep_size & (ep_size - 1)
        or num_local_primary % ep_size
        or num_local_primary < ep_size
    ):
        raise ValueError(
            f"ring touch balance needs a power-of-two ep_size in [2, 8] dividing "
            f"num_local_primary >= ep_size, got ep_size={ep_size}, "
            f"num_local_primary={num_local_primary}"
        )
    local_pad = _local_pad(num_local_primary, ep_size)
    if (
        scratch.dtype != torch.int32
        or scratch.numel() != ep_size * local_pad
        or not scratch.is_contiguous()
        or scratch.device != topk_ids.device
    ):
        raise ValueError("scratch must come from touch_balance_scratch on the ids' device")
    if stats is not None and (
        stats.dtype != torch.int64
        or stats.numel() != NUM_TOUCH_BALANCE_STATS
        or stats.device != topk_ids.device
    ):
        raise ValueError(f"stats must be {NUM_TOUCH_BALANCE_STATS} int64 on the ids' device")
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
    single_chunk = numel <= _MAX_SINGLE_BLOCK
    block = max(256, triton.next_power_of_2(numel)) if single_chunk else _CHUNK_BLOCK
    _ep_touch_balance_kernel[(1,)](
        topk_ids,
        dp_real_rows if has_real_rows else topk_ids,
        scratch,
        out,
        stats if stats is not None else out,
        numel,
        dp_slot_rows if has_real_rows else 1,
        ep_rank,
        TOPK=topk,
        EP=ep_size,
        LOCAL=num_local_primary,
        LOCAL_PAD=local_pad,
        BLOCK=block,
        SINGLE_CHUNK=single_chunk,
        MAX_STEPS=_MAX_STEPS,
        TILE_M=_TILE_M,
        TOUCH_COST=_TOUCH_COST,
        TILE_COST=_TILE_COST,
        MAX_COST=_MAX_COST,
        KEY_SHIFT=(2 * ep_size * ep_size).bit_length() - 1,
        HAS_REAL_ROWS=has_real_rows,
        HAS_STATS=stats is not None,
        num_warps=_NUM_WARPS,
    )
    return out
