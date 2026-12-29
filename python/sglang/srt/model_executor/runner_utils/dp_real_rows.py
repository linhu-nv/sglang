"""Real rows per DP slot of a decode graph's MAX_LEN-gathered MoE input, staged before
each replay so the routed MoE drops pad rows (SGLANG_OPT_MASK_DP_PAD_MOE)."""

from __future__ import annotations

import logging
from typing import List, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import dp_slot_in
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.device import is_cuda

logger = logging.getLogger(__name__)

# Above any slot size, so every gathered row stays real.
KEEP_ALL_ROWS = 2**31 - 1
# Arbitrary: often enough to show a benchmark's pad share, rare enough to stay quiet.
_LOG_EVERY_REPLAYS = 1000


class DpRealRows:
    """One graph runner's ``[num_dp_ranks]`` int64 real-row counts. The captured MoE
    dispatch reads them by address, so each replay must stage its own counts first."""

    def __init__(self, *, num_dp_ranks: int, device: torch.device, label: str):
        self.buffer = torch.full(
            (num_dp_ranks,), KEEP_ALL_ROWS, dtype=torch.int64, device=device
        )
        self._label = label
        self._logs = get_parallel().tp_rank == 0
        self._warned = False
        self._replays = 0
        self._gathered_rows = 0
        self._pad_rows = 0

    @classmethod
    def create(
        cls,
        *,
        gathers_mlp: bool,
        num_dp_ranks: int,
        device: torch.device,
        label: str,
    ) -> Optional[DpRealRows]:
        if not (gathers_mlp and envs.SGLANG_OPT_MASK_DP_PAD_MOE.get() and is_cuda()):
            return None
        return cls(num_dp_ranks=num_dp_ranks, device=device, label=label)

    def keep_all(self) -> None:
        """Count every row as real: capture, or a replay whose counts do not fit."""
        self.buffer.fill_(KEEP_ALL_ROWS)

    def stage(
        self,
        *,
        global_num_tokens: Optional[List[int]],
        global_num_tokens_gpu: Optional[torch.Tensor],
        local_rows: int,
        slot_rows: int,
        record: bool,
    ) -> None:
        """Stage this replay's per-rank real rows. Each DP slot holds ``slot_rows``
        rows, of which this rank's first ``local_rows`` are real;
        ``global_num_tokens_gpu`` is the device copy of ``global_num_tokens``."""
        if not self._counts_fit(
            global_num_tokens,
            global_num_tokens_gpu,
            local_rows=local_rows,
            slot_rows=slot_rows,
        ):
            if not self._warned:
                self._warned = True
                logger.warning(
                    "MoE DP pad-row drop (%s) off for a replay: counts %s do not fit "
                    "%d local rows in DP slots of %d rows",
                    self._label,
                    global_num_tokens,
                    local_rows,
                    slot_rows,
                )
            self.keep_all()
            return
        self.buffer.copy_(global_num_tokens_gpu, non_blocking=True)
        if record and self._logs:
            self._record(global_num_tokens, slot_rows=slot_rows)

    def _counts_fit(
        self,
        counts: Optional[List[int]],
        counts_gpu: Optional[torch.Tensor],
        *,
        local_rows: int,
        slot_rows: int,
    ) -> bool:
        return (
            counts is not None
            and counts_gpu is not None
            and len(counts) == self.buffer.numel()
            and counts_gpu.shape == self.buffer.shape
            and counts[dp_slot_in(counts)] == local_rows
            and min(counts) >= 0
            and max(counts) <= slot_rows
        )

    def _record(self, counts: List[int], *, slot_rows: int) -> None:
        gathered = len(counts) * slot_rows
        self._replays += 1
        self._gathered_rows += gathered
        self._pad_rows += gathered - sum(counts)
        if self._replays < _LOG_EVERY_REPLAYS:
            return
        logger.info(
            "MoE DP pad-row drop (%s): %.1f%% of %.1f gathered rows per replay "
            "dropped over the last %d replays",
            self._label,
            100.0 * self._pad_rows / max(self._gathered_rows, 1),
            self._gathered_rows / self._replays,
            self._replays,
        )
        self._replays = self._gathered_rows = self._pad_rows = 0
