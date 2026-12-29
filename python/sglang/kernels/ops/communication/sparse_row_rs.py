"""Sparse-row FP8 push reduce-scatter over cudaIpc receive regions (8 ranks, 5120-wide bf16 rows).

Coverage: CUDA sm_70+ (release/acquire.sys PTX), world size 8, row width 5120, bf16 in/out,
0 < m <= max_rows. Two schedules share the region: flat (push + wait_reduce) and island
(island_push + island_proxy_reduce + island_home_reduce, the 2x4 tree). The protocol, slot
layout and numerics are documented in ``jit/csrc/distributed/sparse_row_rs.cuh``; the owning
communicator is ``srt/distributed/device_communicators/sparse_row_reduce_scatter.py``.
"""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

SPARSE_ROW_RS_WORLD = 8
SPARSE_ROW_RS_ROW_ELEMS = 5120
# kSlots in sparse_row_rs.cuh: 8 flat source slots, plus the island cross slot.
SPARSE_ROW_RS_SLOTS = 9
# PayloadKind in sparse_row_rs.cuh: the island kernels' wire format.
SPARSE_ROW_RS_PAYLOADS = {"fp8": 0, "nvfp4": 1, "mxfp6": 2}
# Bytes a present row occupies in its 5120 B slot (fp8: the e4m3 row; the scale rides in the tag).
SPARSE_ROW_RS_PAYLOAD_BYTES = {"fp8": 5120, "nvfp4": 2880, "mxfp6": 4000}


def sparse_row_rs_region_bytes(max_rows: int) -> int:
    """Bytes of one rank's receive region: e4m3 payload [9][max_rows][5120] + u32 tags [9][max_rows]."""
    return SPARSE_ROW_RS_SLOTS * max_rows * (SPARSE_ROW_RS_ROW_ELEMS + 4)


@cache_once
def load_sparse_row_rs():
    return load_jit(
        "sparse_row_rs",
        cuda_files=["distributed/sparse_row_rs.cuh"],
        cuda_wrappers=[
            ("sparse_row_rs_push", "sparse_row_rs::push"),
            ("sparse_row_rs_wait_reduce", "sparse_row_rs::wait_reduce"),
            ("sparse_row_rs_island_push", "sparse_row_rs::island_push"),
            ("sparse_row_rs_island_proxy_reduce", "sparse_row_rs::island_proxy_reduce"),
            ("sparse_row_rs_island_home_reduce", "sparse_row_rs::island_home_reduce"),
            ("sparse_row_rs_island_push_packed", "sparse_row_rs::island_push_packed"),
            (
                "sparse_row_rs_island_proxy_reduce_packed",
                "sparse_row_rs::island_proxy_reduce_packed",
            ),
            (
                "sparse_row_rs_island_home_reduce_packed",
                "sparse_row_rs::island_home_reduce_packed",
            ),
        ],
    )


def sparse_row_rs_push(
    inp: torch.Tensor, bases: torch.Tensor, rank: int, max_rows: int
) -> None:
    """Flat: push this rank's nonzero rows of ``inp`` [8 * m, 5120] into every rank's region.

    ``bases`` is a device int64[8] holding each rank's region address as mapped in this process.
    """
    load_sparse_row_rs().sparse_row_rs_push(inp, bases, rank, max_rows)


def sparse_row_rs_wait_reduce(
    out: torch.Tensor,
    local_base: int,
    rank: int,
    max_rows: int,
    timeout_ns: int,
    err_ptr: int,
) -> None:
    """Flat: wait for all 8 sources of this rank's rows and write their sum into ``out`` [m, 5120].

    A wait longer than ``timeout_ns`` sets a bit in the u32 at device address ``err_ptr``.
    """
    load_sparse_row_rs().sparse_row_rs_wait_reduce(
        out, local_base, rank, max_rows, timeout_ns, err_ptr
    )


def sparse_row_rs_island_push(
    inp: torch.Tensor, bases: torch.Tensor, rank: int, max_rows: int
) -> None:
    """Island: push the nonzero rows homed at the 3 island peers and at their pairs (to the peers)."""
    load_sparse_row_rs().sparse_row_rs_island_push(inp, bases, rank, max_rows)


def sparse_row_rs_island_proxy_reduce(
    inp: torch.Tensor,
    local_base: int,
    pair_base: int,
    rank: int,
    max_rows: int,
    timeout_ns: int,
    err_ptr: int,
) -> None:
    """Island: sum the island's contributions to the pair's rows and push them across the socket."""
    load_sparse_row_rs().sparse_row_rs_island_proxy_reduce(
        inp, local_base, pair_base, rank, max_rows, timeout_ns, err_ptr
    )


def sparse_row_rs_island_home_reduce(
    out: torch.Tensor,
    inp: torch.Tensor,
    local_base: int,
    rank: int,
    max_rows: int,
    timeout_ns: int,
    err_ptr: int,
) -> None:
    """Island: sum the island's contributions and the pair's cross row into ``out`` [m, 5120]."""
    load_sparse_row_rs().sparse_row_rs_island_home_reduce(
        out, inp, local_base, rank, max_rows, timeout_ns, err_ptr
    )


def sparse_row_rs_island_push_packed(
    inp: torch.Tensor, bases: torch.Tensor, rank: int, max_rows: int, payload: int
) -> None:
    """``sparse_row_rs_island_push`` with the NVFP4 (1) or MXFP6 (2) payload."""
    load_sparse_row_rs().sparse_row_rs_island_push_packed(
        inp, bases, rank, max_rows, payload
    )


def sparse_row_rs_island_proxy_reduce_packed(
    inp: torch.Tensor,
    local_base: int,
    pair_base: int,
    rank: int,
    max_rows: int,
    timeout_ns: int,
    err_ptr: int,
    payload: int,
) -> None:
    """``sparse_row_rs_island_proxy_reduce`` with the NVFP4 (1) or MXFP6 (2) payload."""
    load_sparse_row_rs().sparse_row_rs_island_proxy_reduce_packed(
        inp, local_base, pair_base, rank, max_rows, timeout_ns, err_ptr, payload
    )


def sparse_row_rs_island_home_reduce_packed(
    out: torch.Tensor,
    inp: torch.Tensor,
    local_base: int,
    rank: int,
    max_rows: int,
    timeout_ns: int,
    err_ptr: int,
    payload: int,
) -> None:
    """``sparse_row_rs_island_home_reduce`` with the NVFP4 (1) or MXFP6 (2) payload."""
    load_sparse_row_rs().sparse_row_rs_island_home_reduce_packed(
        out, inp, local_base, rank, max_rows, timeout_ns, err_ptr, payload
    )
