"""Paired block-verification vs token-wise accept statistics of a DSpark verify step.

On the same sampled draft block, accumulates the realized block-verification accept
length and the token-wise chain verifier's expected accept length
sum_i prod_{j<=i} min(1, p_j(x_j) / q_j(x_j)), plus per-position ratios and a histogram.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

# int64 fixed point keeps the in-place sums exact and independent of atomic order.
ACCEPT_STATS_SCALE = float(1 << 24)
_BLOCK_B = 64


def num_block_verify_accept_stats(gamma: int) -> int:
    # rows, sum tau, sum E_tok, sum (tau - E_tok)^2, gamma ratios, gamma + 1 bins.
    return 4 + 2 * gamma + 1


@triton.jit(do_not_specialize=["bs"])
def _block_verify_accept_stats_kernel(
    candidates_ptr,
    target_probs_ptr,
    draft_probs_ptr,
    correct_len_ptr,
    skip_rows_ptr,
    acc_ptr,
    bs,
    stride_cand_b,
    stride_cand_s,
    stride_tp_b,
    stride_tp_s,
    stride_dp_b,
    stride_dp_s,
    GAMMA: tl.constexpr,
    HAS_SKIP_ROWS: tl.constexpr,
    NUM_STATS: tl.constexpr,
    STATS_PAD: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    valid = rows < bs
    if HAS_SKIP_ROWS:
        skip = tl.load(skip_rows_ptr + rows, mask=valid, other=1)
        valid = valid & (skip == 0)
    rows64 = rows.to(tl.int64)
    stat_ids = tl.arange(0, STATS_PAD)
    stats = tl.zeros([STATS_PAD], dtype=tl.float32)

    running = tl.where(valid, 1.0, 0.0)
    expected = tl.zeros([BLOCK_B], dtype=tl.float32)
    for j in tl.static_range(GAMMA):
        token = tl.load(
            candidates_ptr + rows64 * stride_cand_b + (j + 1) * stride_cand_s,
            mask=valid,
            other=0,
        ).to(tl.int64)
        p = tl.load(
            target_probs_ptr + rows64 * stride_tp_b + j * stride_tp_s + token,
            mask=valid,
            other=0.0,
        )
        q = tl.load(
            draft_probs_ptr + rows64 * stride_dp_b + j * stride_dp_s + token,
            mask=valid,
            other=1.0,
        )
        # Same guard as the classic kernel: a non-probability q accepts nothing.
        q_is_prob = (q > 0.0) & (q <= 1.0)
        ratio = tl.where(valid & q_is_prob, tl.minimum(p / q, 1.0), 0.0)
        running = running * ratio
        expected += running
        stats = tl.where(stat_ids == 4 + j, tl.sum(ratio, axis=0), stats)

    tau = tl.load(correct_len_ptr + rows, mask=valid, other=0).to(tl.int32)
    tau_f = tl.where(valid, tau.to(tl.float32), 0.0)
    diff = tau_f - expected
    stats = tl.where(stat_ids == 0, tl.sum(valid.to(tl.float32), axis=0), stats)
    stats = tl.where(stat_ids == 1, tl.sum(tau_f, axis=0), stats)
    stats = tl.where(stat_ids == 2, tl.sum(expected, axis=0), stats)
    stats = tl.where(stat_ids == 3, tl.sum(diff * diff, axis=0), stats)
    for k in tl.static_range(GAMMA + 1):
        in_bin = tl.where(valid & (tau == k), 1.0, 0.0)
        stats = tl.where(stat_ids == 4 + GAMMA + k, tl.sum(in_bin, axis=0), stats)

    fixed = (stats * SCALE + 0.5).to(tl.int64)
    tl.atomic_add(acc_ptr + stat_ids, fixed, mask=stat_ids < NUM_STATS)


def _as_uint8(mask: torch.Tensor) -> torch.Tensor:
    return mask.view(torch.uint8) if mask.dtype == torch.bool else mask.to(torch.uint8)


def accumulate_block_verify_accept_stats(
    *,
    candidates: torch.Tensor,
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    correct_len: torch.Tensor,
    skip_rows: Optional[torch.Tensor],
    acc: torch.Tensor,
) -> None:
    """Add this step's sums to ``acc`` (int64, fixed point ``ACCEPT_STATS_SCALE``)."""
    bs, num_slots = candidates.shape
    gamma = num_slots - 1
    num_stats = num_block_verify_accept_stats(gamma)
    assert acc.dtype == torch.int64 and acc.numel() == num_stats
    assert target_probs.stride(-1) == 1 and draft_probs.stride(-1) == 1
    assert target_probs.shape[1] >= gamma and draft_probs.shape[1] >= gamma
    if bs == 0:
        return
    has_skip_rows = skip_rows is not None
    _block_verify_accept_stats_kernel[(triton.cdiv(bs, _BLOCK_B),)](
        candidates,
        target_probs,
        draft_probs,
        correct_len,
        _as_uint8(skip_rows) if has_skip_rows else correct_len,
        acc,
        bs,
        candidates.stride(0),
        candidates.stride(1),
        target_probs.stride(0),
        target_probs.stride(1),
        draft_probs.stride(0),
        draft_probs.stride(1),
        GAMMA=gamma,
        HAS_SKIP_ROWS=has_skip_rows,
        NUM_STATS=num_stats,
        STATS_PAD=triton.next_power_of_2(num_stats),
        SCALE=ACCEPT_STATS_SCALE,
        BLOCK_B=_BLOCK_B,
        num_warps=2,
    )
