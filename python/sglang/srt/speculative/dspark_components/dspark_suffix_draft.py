"""Copy drafts from a request's own token history (DSpark suffix extension).

DSpark's draft attends only a short sliding window, so it cannot see the long
context a request copies from (paths, identifiers, tool-call JSON, code lines).
Each decode step this finds the longest suffix of the request's history, ending
at the anchor, that occurred earlier. When the match is at least ``min_match``
tokens and its next token equals DSpark's first draft token, draft positions
2..gamma are replaced by the copied continuation. Given the history and the first
draft token the copy is deterministic, so the accept uses a one-hot draft
distribution at those positions and rejection sampling stays exact.

The history is a device buffer indexed by req_pool_idx, allocated once with the
KV pools: filled from the host when a request first runs a decode step in its
slot, then appended on the device from each verify's committed tokens, so no step
reads anything back to the host. A failure in any hook turns the copy off on its
rank only; verify shapes and collectives never depend on the copy.
"""

from __future__ import annotations

import logging
import traceback
from typing import Optional

import msgspec
import numpy as np
import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Bits of the packed (match_len, end position) key below the match length.
_END_BITS = 26
# Longest suffix the matcher measures; longer matches count as this long.
_MAX_MATCH = 16
_MATCH_BLOCK = 2048
_ONE_HOT_BLOCK = 4096
# Tokens of headroom for generated output beyond the loaded window.
_OUTPUT_HEADROOM = 16384
# Arbitrary cap on the history buffer per GPU; a larger request pool loads a
# shorter window instead.
_MAX_HISTORY_BYTES = 256 << 20
_MIN_HISTORY_COLS = 4096

# Device counters (int64). Rows are verify request-steps on this rank.
_STAT_ROWS = 0
_STAT_STALE_ROWS = 1  # the history does not end at this step's anchor
_STAT_LONG_MATCH_ROWS = 2  # match_len >= min_match
_STAT_COPY_ROWS = 3
_STAT_COPY_ACCEPT = 4  # sum of commit lens (accept length incl. bonus) on copy rows
_STAT_OTHER_ACCEPT = 5
# Shadow precision on rows that did not copy, per match-length threshold: rows,
# first-token hits, leading agreeing tokens (capped by the commit), committed tokens.
_SHADOW_THRESHOLDS = (4, 6, 8)
_STAT_SHADOW_BASE = 6
_NUM_STATS = _STAT_SHADOW_BASE + 4 * len(_SHADOW_THRESHOLDS)

# Why a step ran without the copy (host counters for the decode log line).
SKIP_GRAMMAR = "grammar"
SKIP_GRAPH_ACCEPT = "graph"  # the accept runs in a CUDA graph off its own buffers
SKIP_ACCEPT_PATH = "path"  # sharded or block-wise rejection reads raw draft logits
SKIP_WATERMARK = "watermark"
SKIP_SHAPE = "shape"
_SKIP_REASONS = (
    SKIP_GRAMMAR,
    SKIP_GRAPH_ACCEPT,
    SKIP_ACCEPT_PATH,
    SKIP_WATERMARK,
    SKIP_SHAPE,
)


class SuffixDraftStep(msgspec.Struct, frozen=True):
    # [bs, gamma] int64: DSpark's drafts with the copy rows' positions 1.. replaced.
    draft_tokens: torch.Tensor
    # [bs, gamma + 1] int64: [anchor | draft_tokens].
    verify_ids: torch.Tensor
    # [bs] int32: 1 where draft positions 1.. are the deterministic copy.
    copy_rows: torch.Tensor
    # [bs] int32: suffix match length, -1 when the history is stale.
    match_lens: torch.Tensor
    # [bs, gamma] int64: the copied continuation (-1 without a match).
    continuations: torch.Tensor


@triton.jit
def _load_slot_len(
    req_pool_indices_ptr, history_lens_ptr, row, num_slots, history_cols
):
    # Clamped so a bad slot or length reads a wrong row instead of faulting.
    slot = tl.load(req_pool_indices_ptr + row).to(tl.int64)
    slot = tl.minimum(tl.maximum(slot, 0), num_slots - 1)
    hist_len = tl.load(history_lens_ptr + slot)
    hist_len = tl.minimum(tl.maximum(hist_len, 0), history_cols)
    return slot, hist_len


@triton.jit
def _suffix_match_kernel(
    history_ptr,
    history_lens_ptr,
    req_pool_indices_ptr,
    best_ptr,
    history_stride,
    num_slots,
    history_cols,
    NUM_CONT: tl.constexpr,
    MAX_MATCH: tl.constexpr,
    END_BITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    start = tl.program_id(1) * BLOCK
    slot, hist_len = _load_slot_len(
        req_pool_indices_ptr, history_lens_ptr, row, num_slots, history_cols
    )
    # A match ends at j <= last_end so its NUM_CONT continuation tokens exist.
    last_end = hist_len - 1 - NUM_CONT
    if start <= last_end:
        base = history_ptr + slot * history_stride
        anchor = tl.load(base + hist_len - 1)
        offs = start + tl.arange(0, BLOCK)
        alive = offs <= last_end
        toks = tl.load(base + offs, mask=alive, other=-1)
        alive = alive & (toks == anchor)
        if tl.max(alive.to(tl.int32), axis=0) > 0:
            match_len = alive.to(tl.int32)
            for i in tl.static_range(1, MAX_MATCH):
                query_pos = hist_len - 1 - i
                query_tok = tl.load(base + tl.maximum(query_pos, 0))
                pos = offs - i
                toks = tl.load(base + pos, mask=alive & (pos >= 0), other=-1)
                alive = alive & (pos >= 0) & (query_pos >= 0) & (toks == query_tok)
                match_len += alive.to(tl.int32)
            # The longest match wins; among equals the latest one.
            keys = tl.where(match_len > 0, (match_len << END_BITS) | offs, 0)
            tl.atomic_max(best_ptr + row, tl.max(keys, axis=0))


@triton.jit
def _suffix_select_kernel(
    history_ptr,
    history_lens_ptr,
    req_pool_indices_ptr,
    best_ptr,
    draft_tokens_ptr,
    anchors_ptr,
    out_draft_ptr,
    out_verify_ptr,
    copy_rows_ptr,
    match_lens_ptr,
    cont_ptr,
    history_stride,
    draft_stride,
    anchor_stride,
    num_slots,
    history_cols,
    min_match,
    vocab_size,
    GAMMA: tl.constexpr,
    GAMMA_P2: tl.constexpr,
    END_BITS: tl.constexpr,
):
    row = tl.program_id(0)
    slot, hist_len = _load_slot_len(
        req_pool_indices_ptr, history_lens_ptr, row, num_slots, history_cols
    )
    base = history_ptr + slot * history_stride
    anchor = tl.load(anchors_ptr + row * anchor_stride).to(tl.int64)
    hist_anchor = tl.load(base + tl.maximum(hist_len - 1, 0)).to(tl.int64)
    fresh = (hist_len > 0) & (hist_anchor == anchor)

    best = tl.load(best_ptr + row)
    match_len = tl.where(fresh, best >> END_BITS, 0)
    end = (best & ((1 << END_BITS) - 1)).to(tl.int64)
    # The matcher only keeps ends whose continuation lies inside the history.
    has_cont = (match_len > 0) & (end + GAMMA < hist_len)

    cols = tl.arange(0, GAMMA_P2)
    in_block = cols < GAMMA
    cont = tl.load(base + end + 1 + cols, mask=in_block & has_cont, other=-1).to(
        tl.int64
    )
    drafts = tl.load(
        draft_tokens_ptr + row * draft_stride + cols, mask=in_block, other=0
    ).to(tl.int64)
    first_cont = tl.sum(tl.where(cols == 0, cont, 0), axis=0)
    first_draft = tl.sum(tl.where(cols == 0, drafts, 0), axis=0)
    in_vocab = (
        tl.sum((in_block & ((cont < 0) | (cont >= vocab_size))).to(tl.int32), axis=0)
        == 0
    )
    copy = has_cont & (match_len >= min_match) & (first_cont == first_draft) & in_vocab

    new_drafts = tl.where(copy & (cols >= 1), cont, drafts)
    tl.store(out_draft_ptr + row * GAMMA + cols, new_drafts, mask=in_block)
    tl.store(out_verify_ptr + row * (GAMMA + 1), anchor)
    tl.store(out_verify_ptr + row * (GAMMA + 1) + 1 + cols, new_drafts, mask=in_block)
    tl.store(copy_rows_ptr + row, copy.to(tl.int32))
    tl.store(match_lens_ptr + row, tl.where(fresh, match_len, -1))
    tl.store(cont_ptr + row * GAMMA + cols, cont, mask=in_block)


@triton.jit
def _suffix_commit_kernel(
    history_ptr,
    history_lens_ptr,
    req_pool_indices_ptr,
    out_tokens_ptr,
    commit_lens_ptr,
    copy_rows_ptr,
    match_lens_ptr,
    cont_ptr,
    stats_ptr,
    history_stride,
    out_stride,
    num_slots,
    history_cols,
    min_match,
    GAMMA: tl.constexpr,
    WIDTH: tl.constexpr,
    WIDTH_P2: tl.constexpr,
    STATS: tl.constexpr,
    SHADOW_BASE: tl.constexpr,
):
    row = tl.program_id(0)
    slot, hist_len = _load_slot_len(
        req_pool_indices_ptr, history_lens_ptr, row, num_slots, history_cols
    )
    num_commit = tl.load(commit_lens_ptr + row).to(tl.int32)
    num_commit = tl.minimum(tl.maximum(num_commit, 0), WIDTH)
    cols = tl.arange(0, WIDTH_P2)
    committed = cols < num_commit
    toks = tl.load(out_tokens_ptr + row * out_stride + cols, mask=committed, other=0)
    # A full history disables the slot until its next fill.
    fits = (hist_len > 0) & (hist_len + num_commit <= history_cols)
    base = history_ptr + slot * history_stride
    tl.store(base + hist_len + cols, toks.to(tl.int32), mask=committed & fits)
    tl.store(history_lens_ptr + slot, tl.where(fits, hist_len + num_commit, 0))

    if STATS:
        copy = tl.load(copy_rows_ptr + row)
        match_len = tl.load(match_lens_ptr + row)
        tl.atomic_add(stats_ptr + 0, 1)
        tl.atomic_add(stats_ptr + 1, (match_len < 0).to(tl.int64))
        tl.atomic_add(stats_ptr + 2, (match_len >= min_match).to(tl.int64))
        tl.atomic_add(stats_ptr + 3, (copy != 0).to(tl.int64))
        commit64 = num_commit.to(tl.int64)
        tl.atomic_add(stats_ptr + 4, tl.where(copy != 0, commit64, 0))
        tl.atomic_add(stats_ptr + 5, tl.where(copy != 0, 0, commit64))
        cont = tl.load(cont_ptr + row * GAMMA + cols, mask=cols < GAMMA, other=-1)
        bad = (cont != toks) | (cols >= num_commit) | (cols >= GAMMA)
        leading = tl.min(tl.where(bad, cols, WIDTH_P2), axis=0).to(tl.int64)
        first_hit = (
            tl.sum(tl.where(cols == 0, (cont == toks).to(tl.int32), 0), axis=0) > 0
        ).to(tl.int64)
        for t in tl.static_range(3):
            threshold = 4 + 2 * t
            shadow = (copy == 0) & (match_len >= threshold)
            shadow64 = shadow.to(tl.int64)
            off = SHADOW_BASE + 4 * t
            tl.atomic_add(stats_ptr + off, shadow64)
            tl.atomic_add(stats_ptr + off + 1, shadow64 * first_hit)
            tl.atomic_add(stats_ptr + off + 2, shadow64 * leading)
            tl.atomic_add(stats_ptr + off + 3, shadow64 * commit64)


@triton.jit
def _one_hot_copy_rows_kernel(
    probs_ptr,
    draft_tokens_ptr,
    copy_rows_ptr,
    vocab_size,
    probs_stride_b,
    probs_stride_s,
    draft_stride,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    pos = tl.program_id(1) + 1
    if tl.load(copy_rows_ptr + row) != 0:
        token = tl.load(draft_tokens_ptr + row * draft_stride + pos)
        offs = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
        values = tl.where(offs == token, 1.0, 0.0)
        tl.store(
            probs_ptr + row * probs_stride_b + pos * probs_stride_s + offs,
            values,
            mask=offs < vocab_size,
        )


def one_hot_copy_rows_(
    draft_probs: torch.Tensor, draft_tokens: torch.Tensor, copy_rows: torch.Tensor
) -> torch.Tensor:
    """Set positions 1.. of the copy rows of ``draft_probs`` [bs, gamma, vocab] to
    one-hot at ``draft_tokens`` [bs, gamma], in place."""
    bs, gamma, vocab_size = draft_probs.shape
    if tuple(draft_tokens.shape) != (bs, gamma) or tuple(copy_rows.shape) != (bs,):
        raise ValueError(
            f"copy rows {tuple(copy_rows.shape)} / draft tokens "
            f"{tuple(draft_tokens.shape)} do not match draft probs "
            f"{tuple(draft_probs.shape)}"
        )
    if bs == 0 or gamma < 2:
        return draft_probs
    if not draft_probs.is_cuda:
        rows = copy_rows.nonzero().flatten()
        positions = draft_probs[rows, 1:]
        positions.zero_()
        positions.scatter_(-1, draft_tokens[rows, 1:].unsqueeze(-1), 1.0)
        draft_probs[rows, 1:] = positions
        return draft_probs
    assert draft_probs.stride(2) == 1
    grid = (bs, gamma - 1, triton.cdiv(vocab_size, _ONE_HOT_BLOCK))
    _one_hot_copy_rows_kernel[grid](
        draft_probs,
        draft_tokens,
        copy_rows,
        vocab_size,
        draft_probs.stride(0),
        draft_probs.stride(1),
        draft_tokens.stride(0),
        BLOCK=_ONE_HOT_BLOCK,
    )
    return draft_probs


def history_shape(*, num_slots: int, window: int) -> tuple[int, int]:
    """(history columns, loaded window) for ``num_slots`` request slots."""
    cols = window + _OUTPUT_HEADROOM
    budget_cols = _MAX_HISTORY_BYTES // (4 * max(num_slots, 1))
    if cols > budget_cols:
        cols = max(budget_cols, _MIN_HISTORY_COLS)
    cols = min(cols, (1 << _END_BITS) - 1)
    return cols, min(window, max(cols - _OUTPUT_HEADROOM, cols // 2))


class DsparkSuffixDraft:
    def __init__(
        self,
        *,
        gamma: int,
        min_match: int,
        window: int,
        vocab_size: int,
        num_slots: int,
        device,
        dp_rank: int,
    ) -> None:
        if not 1 <= min_match <= _MAX_MATCH:
            raise ValueError(
                f"SGLANG_DSPARK_SUFFIX_MIN_MATCH must be in [1, {_MAX_MATCH}], "
                f"got {min_match}"
            )
        if window < 1 or num_slots < 1:
            raise ValueError(
                f"DSpark suffix draft needs a positive window and slot count, got "
                f"window {window}, {num_slots} slots"
            )
        self._gamma = int(gamma)
        self._min_match = int(min_match)
        self._vocab_size = int(vocab_size)
        self._num_slots = int(num_slots)
        self._device = device
        self._dp_rank = int(dp_rank)
        self._pin = torch.device(device).type == "cuda"
        self._history_cols, self._window = history_shape(
            num_slots=self._num_slots, window=int(window)
        )
        # Allocated once here, before CUDA-graph capture takes the remaining memory.
        self._history = torch.zeros(
            (self._num_slots, self._history_cols), dtype=torch.int32, device=device
        )
        self._history_lens = torch.zeros(
            (self._num_slots,), dtype=torch.int32, device=device
        )
        self._stats = torch.zeros((_NUM_STATS,), dtype=torch.int64, device=device)
        self._host_stats = torch.zeros(
            (_NUM_STATS,), dtype=torch.int64, device="cpu", pin_memory=self._pin
        )
        self._host_stats_ready: Optional[torch.cuda.Event] = None
        # req_pool_idx -> rid of the request whose tokens the slot holds.
        self._slot_owners: list[Optional[str]] = [None] * self._num_slots
        self._num_fills = 0
        self._disabled_reason: Optional[str] = None
        self._step_ct = 0
        self._skip_cts = {reason: 0 for reason in _SKIP_REASONS}
        self._sampled_step_ct = 0
        self._mixed_step_ct = 0
        self._top_p_step_ct = 0
        self._top_k_step_ct = 0
        self._min_p_step_ct = 0

    @property
    def history_bytes(self) -> int:
        return self._num_slots * self._history_cols * 4

    @property
    def history_cols(self) -> int:
        return self._history_cols

    @property
    def window(self) -> int:
        return self._window

    @property
    def enabled(self) -> bool:
        return self._disabled_reason is None

    def disable(self, *, stage: str, exc: BaseException) -> None:
        """Turn the copy off on this rank; later steps run DSpark's own drafts."""
        if self._disabled_reason is not None:
            return
        # The decode log line separates its fields with commas.
        message = " ".join(str(exc).split()).replace(",", ";")[:200]
        self._disabled_reason = f"{type(exc).__name__}: {message} (in {stage})"
        logger.error(
            "DSpark suffix draft DISABLED on DP rank %d after a failure in %s:\n%s",
            self._dp_rank,
            stage,
            "".join(traceback.format_exception(exc)),
        )

    # --- history ------------------------------------------------------------

    def admit(self, reqs) -> None:
        """Load the history of requests running their first decode step in a slot."""
        fills: list[tuple[int, int]] = []
        for req in reqs:
            slot = req.kv.req_pool_idx
            if slot is None:
                continue
            if not 0 <= slot < self._num_slots:
                raise IndexError(
                    f"req_pool_idx {slot} outside the {self._num_slots} history slots"
                )
            if self._slot_owners[slot] == req.rid:
                continue
            self._slot_owners[slot] = req.rid
            fills.append((slot, self._fill_slot(req, slot)))
        if not fills:
            return
        slots = torch.tensor(
            [s for s, _ in fills], dtype=torch.int64, device="cpu", pin_memory=self._pin
        )
        lens = torch.tensor(
            [n for _, n in fills], dtype=torch.int32, device="cpu", pin_memory=self._pin
        )
        self._history_lens.index_copy_(
            0,
            slots.to(self._device, non_blocking=self._pin),
            lens.to(self._device, non_blocking=self._pin),
        )
        self._num_fills += len(fills)

    def _fill_slot(self, req, slot: int) -> int:
        origin = req.origin_input_ids
        output = req.output_ids
        total = len(origin) + len(output)
        num_tokens = min(total, self._window)
        if num_tokens == 0:
            return 0
        start = total - num_tokens
        # The caching host allocator keeps a pinned block until its copy completes.
        buffer = torch.empty(
            (num_tokens,), dtype=torch.int32, device="cpu", pin_memory=self._pin
        )
        host = buffer.numpy()
        # Runs on the decode step's host path, so keep the cast vectorized: an
        # element-wise copy of a 128k-token window costs ~5 ms, this ~0.1 ms.
        num_origin = max(len(origin) - start, 0)
        if num_origin > 0:
            host[:num_origin] = np.asarray(origin[start:], dtype=np.int64)
        num_output = num_tokens - num_origin
        if num_output > 0:
            host[num_origin:num_tokens] = np.asarray(
                output[len(output) - num_output :], dtype=np.int64
            )
        self._history[slot, :num_tokens].copy_(buffer, non_blocking=self._pin)
        return num_tokens

    # --- per step -----------------------------------------------------------

    def note_step(self, *, sampling_info, skip: Optional[str]) -> None:
        """Host counters: why a step ran without the copy, and which truncations
        its sampled requests use."""
        self._step_ct += 1
        if skip is not None:
            self._skip_cts[skip] += 1
        if sampling_info is None or sampling_info.is_all_greedy:
            return
        self._sampled_step_ct += 1
        self._mixed_step_ct += int(sampling_info.is_any_greedy)
        self._top_p_step_ct += int(sampling_info.need_top_p_sampling)
        self._top_k_step_ct += int(sampling_info.need_top_k_sampling)
        self._min_p_step_ct += int(sampling_info.need_min_p_sampling)

    def propose(
        self,
        *,
        req_pool_indices: torch.Tensor,
        anchors: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> SuffixDraftStep:
        bs, gamma = draft_tokens.shape
        if gamma != self._gamma or tuple(anchors.shape) != (bs,):
            raise ValueError(
                f"draft block {tuple(draft_tokens.shape)} / anchors "
                f"{tuple(anchors.shape)} do not match gamma {self._gamma}"
            )
        if tuple(req_pool_indices.shape) != (bs,):
            raise ValueError(
                f"{tuple(req_pool_indices.shape)} req_pool_indices for {bs} rows"
            )
        draft_tokens = draft_tokens.contiguous()
        req_pool_indices = req_pool_indices.contiguous()
        device = draft_tokens.device
        best = torch.zeros((bs,), dtype=torch.int32, device=device)
        history = self._history
        grid = (bs, triton.cdiv(self._history_cols, _MATCH_BLOCK))
        _suffix_match_kernel[grid](
            history,
            self._history_lens,
            req_pool_indices,
            best,
            history.stride(0),
            self._num_slots,
            self._history_cols,
            NUM_CONT=gamma,
            MAX_MATCH=_MAX_MATCH,
            END_BITS=_END_BITS,
            BLOCK=_MATCH_BLOCK,
            num_warps=4,
        )
        out_draft = torch.empty((bs, gamma), dtype=torch.int64, device=device)
        out_verify = torch.empty((bs, gamma + 1), dtype=torch.int64, device=device)
        copy_rows = torch.empty((bs,), dtype=torch.int32, device=device)
        match_lens = torch.empty((bs,), dtype=torch.int32, device=device)
        continuations = torch.empty((bs, gamma), dtype=torch.int64, device=device)
        _suffix_select_kernel[(bs,)](
            history,
            self._history_lens,
            req_pool_indices,
            best,
            draft_tokens,
            anchors,
            out_draft,
            out_verify,
            copy_rows,
            match_lens,
            continuations,
            history.stride(0),
            draft_tokens.stride(0),
            anchors.stride(0),
            self._num_slots,
            self._history_cols,
            self._min_match,
            self._vocab_size,
            GAMMA=gamma,
            GAMMA_P2=triton.next_power_of_2(gamma),
            END_BITS=_END_BITS,
            num_warps=1,
        )
        return SuffixDraftStep(
            draft_tokens=out_draft,
            verify_ids=out_verify,
            copy_rows=copy_rows,
            match_lens=match_lens,
            continuations=continuations,
        )

    def commit(
        self,
        *,
        req_pool_indices: torch.Tensor,
        out_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
        step: Optional[SuffixDraftStep],
    ) -> None:
        """Append each request's committed tokens to its history."""
        bs, width = out_tokens.shape
        if bs == 0:
            return
        if tuple(commit_lens.shape) != (bs,) or tuple(req_pool_indices.shape) != (bs,):
            raise ValueError(
                f"commit lens {tuple(commit_lens.shape)} / req_pool_indices "
                f"{tuple(req_pool_indices.shape)} for {bs} rows"
            )
        out_tokens = out_tokens.contiguous()
        req_pool_indices = req_pool_indices.contiguous()
        commit_lens = commit_lens.contiguous()
        history = self._history
        stats = step is not None and step.copy_rows.shape[0] == bs
        _suffix_commit_kernel[(bs,)](
            history,
            self._history_lens,
            req_pool_indices,
            out_tokens,
            commit_lens,
            step.copy_rows if stats else commit_lens,
            step.match_lens if stats else commit_lens,
            step.continuations if stats else out_tokens,
            self._stats,
            history.stride(0),
            out_tokens.stride(0),
            self._num_slots,
            self._history_cols,
            self._min_match,
            GAMMA=self._gamma,
            WIDTH=width,
            WIDTH_P2=triton.next_power_of_2(max(width, self._gamma)),
            STATS=stats,
            SHADOW_BASE=_STAT_SHADOW_BASE,
            num_warps=1,
        )

    # --- observability --------------------------------------------------------

    def log_suffix(self) -> Optional[str]:
        """This rank's cumulative counters for the decode log line; the device ones
        are one log interval late."""
        if self._disabled_reason is not None:
            return f"suffix: DISABLED {self._disabled_reason}"
        text = self._format_stats()
        self._host_stats.copy_(self._stats, non_blocking=self._pin)
        if self._pin:
            self._host_stats_ready = torch.cuda.Event()
            self._host_stats_ready.record()
        return text

    def _format_stats(self) -> str:
        host = self._format_host_counters()
        if self._pin and (
            self._host_stats_ready is None or not self._host_stats_ready.query()
        ):
            return f"suffix: dp {self._dp_rank}, {host}"
        v = self._host_stats.tolist()
        rows = v[_STAT_ROWS]
        if rows <= 0:
            return f"suffix: dp {self._dp_rank}, rows 0, {host}"
        num_copy = v[_STAT_COPY_ROWS]
        num_other = rows - num_copy
        copy_accept = v[_STAT_COPY_ACCEPT] / max(num_copy, 1)
        other_accept = v[_STAT_OTHER_ACCEPT] / max(num_other, 1)
        shadow = []
        for t, threshold in enumerate(_SHADOW_THRESHOLDS):
            off = _STAT_SHADOW_BASE + 4 * t
            n = max(v[off], 1)
            shadow.append(
                f"m{threshold} {v[off] / rows:.3f} first {v[off + 1] / n:.3f} "
                f"lead {v[off + 2] / n:.2f}/{v[off + 3] / n:.2f}"
            )
        return (
            f"suffix: dp {self._dp_rank}, rows {rows}, fills {self._num_fills}, "
            f"stale {v[_STAT_STALE_ROWS] / rows:.4f}, long-match "
            f"{v[_STAT_LONG_MATCH_ROWS] / rows:.4f}, copy {num_copy / rows:.4f}, "
            f"copy acc {copy_accept:.3f} vs other {other_accept:.3f}, shadow "
            f"[{'; '.join(shadow)}], {host}"
        )

    def _format_host_counters(self) -> str:
        steps = max(self._step_ct, 1)
        sampled = max(self._sampled_step_ct, 1)
        skips = " ".join(
            f"{reason} {self._skip_cts[reason] / steps:.3f}"
            for reason in _SKIP_REASONS
            if self._skip_cts[reason]
        )
        return (
            f"steps {self._step_ct} (skip {skips or 'none'}), trunc: sampled-steps "
            f"{self._sampled_step_ct} mixed {self._mixed_step_ct / sampled:.3f} top_p "
            f"{self._top_p_step_ct / sampled:.3f} top_k "
            f"{self._top_k_step_ct / sampled:.3f} min_p "
            f"{self._min_p_step_ct / sampled:.3f}"
        )
