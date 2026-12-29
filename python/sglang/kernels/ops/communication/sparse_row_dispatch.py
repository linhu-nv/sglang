"""Sparse-row FP8 push dispatch over cudaIpc receive regions (8 ranks, 5120-wide bf16 rows).

Coverage: CUDA sm_70+ (release/acquire.sys PTX), world size 8, row width 5120, bf16 rows, int32
global expert ids and fp32 weights with top_k <= 7, 0 < m <= max_rows. Two schedules: the 2x4
island tree (push + proxy + receive) and flat (flat push + receive), flat also in ring mode
(ep_touch_balance replicas). The protocol, slot layout and numerics are documented in
``jit/csrc/distributed/sparse_row_dispatch.cuh``; the owning communicator is
``srt/distributed/device_communicators/sparse_row_dispatch.py``.
"""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

SPARSE_ROW_DISPATCH_WORLD = 8
SPARSE_ROW_DISPATCH_ROW_ELEMS = 5120
SPARSE_ROW_DISPATCH_MAX_TOP_K = 7
# kMetaWords in sparse_row_dispatch.cuh: ids, owner mask and weights of one row.
_META_BYTES = 16 * 4


def sparse_row_dispatch_region_bytes(max_rows: int) -> int:
    """Bytes of one rank's receive region: e4m3 payload, u32 meta and u32 tags, each [8][max_rows]."""
    return (
        SPARSE_ROW_DISPATCH_WORLD
        * max_rows
        * (SPARSE_ROW_DISPATCH_ROW_ELEMS + _META_BYTES + 4)
    )


@cache_once
def load_sparse_row_dispatch():
    return load_jit(
        "sparse_row_dispatch",
        cuda_files=["distributed/sparse_row_dispatch.cuh"],
        cuda_wrappers=[
            ("sparse_row_dispatch_push", "sparse_row_dispatch::push"),
            ("sparse_row_dispatch_flat_push", "sparse_row_dispatch::flat_push"),
            ("sparse_row_dispatch_proxy", "sparse_row_dispatch::proxy"),
            ("sparse_row_dispatch_receive", "sparse_row_dispatch::receive"),
        ],
    )


def sparse_row_dispatch_push(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    real_rows_ptr: int,
    bases: torch.Tensor,
    rank: int,
    max_rows: int,
    experts_per_rank: int,
) -> None:
    """Push this rank's rows ``x`` [m, 5120] to the island peers and the pair that need them.

    ``ids`` [m, top_k] int32 are global expert ids, ``weights`` [m, top_k] fp32; ``real_rows_ptr``
    is the device address of int64[8] real-row counts (0: every row is real); ``bases`` is a device
    int64[8] of each rank's region address as mapped in this process.
    """
    load_sparse_row_dispatch().sparse_row_dispatch_push(
        x, ids, weights, real_rows_ptr, bases, rank, max_rows, experts_per_rank
    )


def sparse_row_dispatch_flat_push(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    real_rows_ptr: int,
    bases: torch.Tensor,
    rank: int,
    max_rows: int,
    experts_per_rank: int,
    ring: bool,
) -> None:
    """Push this rank's rows straight to every rank that needs them (flat schedule, no proxy).

    Arguments as ``sparse_row_dispatch_push``. ``ring``: owners are the ring candidates (home and
    replica holder of every expert) and every real row's meta goes to all ranks.
    """
    load_sparse_row_dispatch().sparse_row_dispatch_flat_push(
        x, ids, weights, real_rows_ptr, bases, rank, max_rows, experts_per_rank, int(ring)
    )


def sparse_row_dispatch_proxy(
    bases: torch.Tensor,
    local_base: int,
    m: int,
    rank: int,
    max_rows: int,
    timeout_ns: int,
    err_ptr: int,
) -> None:
    """Forward the pair's rows to the island peers that own one of their experts.

    A wait longer than ``timeout_ns`` sets a bit in the u32 at device address ``err_ptr``.
    """
    load_sparse_row_dispatch().sparse_row_dispatch_proxy(
        bases, local_base, m, rank, max_rows, timeout_ns, err_ptr
    )


def sparse_row_dispatch_receive(
    out: torch.Tensor,
    out_ids: torch.Tensor,
    out_weights: torch.Tensor,
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    real_rows_ptr: int,
    local_base: int,
    rank: int,
    max_rows: int,
    experts_per_rank: int,
    timeout_ns: int,
    err_ptr: int,
    ring: bool = False,
) -> None:
    """Gather into ``out`` [8m, 5120] the rows this rank owns an expert of, with local ids.

    ``out_ids`` [8m, top_k] int32 gets local expert ids (-1 elsewhere and for rows not
    delivered), ``out_weights`` [8m, top_k] fp32 the routing weights (0 for rows not delivered).
    Rows not delivered are zeroed. ``ring`` (after a ring flat push): ``out_ids`` / ``out_weights``
    get every real row's global ids and weights instead (-1 / 0 for pad rows).
    """
    load_sparse_row_dispatch().sparse_row_dispatch_receive(
        out,
        out_ids,
        out_weights,
        x,
        ids,
        weights,
        real_rows_ptr,
        local_base,
        rank,
        max_rows,
        experts_per_rank,
        int(ring),
        timeout_ns,
        err_ptr,
    )
