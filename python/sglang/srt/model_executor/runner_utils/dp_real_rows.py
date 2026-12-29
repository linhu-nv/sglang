"""Real rows per DP slot of the MAX_LEN-gathered MoE input, staged before each decode
graph replay for the MoE pad-row drop (SGLANG_OPT_MASK_DP_PAD_MOE)."""

from __future__ import annotations

import logging
from typing import List, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import dp_slot_in
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.device import is_cuda

logger = logging.getLogger(__name__)

# Arbitrary; often enough to show a benchmark's pad share, rare enough to stay quiet.
_LOG_EVERY_REPLAYS = 1000
# Above any slot size, so every row stays real.
_KEEP_ALL_ROWS = 2**31 - 1


class DpRealRows:
    """``[num_dp_ranks]`` int64 counts whose address the captured graphs keep."""

    def __init__(self, *, num_dp_ranks: int, device: torch.device, label: str):
        # Keeps every row until a replay stages its counts.
        self.buffer = torch.full(
            (num_dp_ranks,), _KEEP_ALL_ROWS, dtype=torch.int64, device=device
        )
        self._label = label
        self._log = get_parallel().tp_rank == 0
        self._replays = 0
        self._pad_rows = 0
        self._rows = 0
        self._warned = False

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
        """Every row real: capture, or a replay whose layout is not the expected one."""
        self.buffer.fill_(_KEEP_ALL_ROWS)

    def write(
        self,
        *,
        global_num_tokens: Optional[List[int]],
        global_num_tokens_gpu: Optional[torch.Tensor],
        local_rows: int,
        slot_rows: int,
        record: bool,
    ) -> None:
        """Stage this replay's counts; each slot holds ``slot_rows`` rows, this rank's
        first ``local_rows`` real. ``global_num_tokens_gpu`` mirrors the host list."""
        counts = global_num_tokens
        if (
            counts is None
            or global_num_tokens_gpu is None
            or len(counts) != self.buffer.numel()
            or global_num_tokens_gpu.shape != self.buffer.shape
            or counts[dp_slot_in(counts)] != local_rows
            or max(counts) > slot_rows
        ):
            if not self._warned:
                self._warned = True
                logger.warning(
                    "MoE DP pad-row drop (%s) off for a replay: counts %s do not "
                    "match %d local rows in slots of %d",
                    self._label,
                    counts,
                    local_rows,
                    slot_rows,
                )
            self.keep_all()
            return
        self.buffer.copy_(global_num_tokens_gpu, non_blocking=True)
        if record and self._log:
            self._record(pad_rows=len(counts) * slot_rows - sum(counts), slot_rows=slot_rows)

    def _record(self, *, pad_rows: int, slot_rows: int) -> None:
        self._replays += 1
        self._pad_rows += pad_rows
        self._rows += self.buffer.numel() * slot_rows
        if self._replays < _LOG_EVERY_REPLAYS:
            return
        logger.info(
            "MoE DP pad-row drop (%s): %.1f%% of %.1f gathered rows per replay "
            "masked over the last %d replays",
            self._label,
            100.0 * self._pad_rows / max(self._rows, 1),
            self._rows / self._replays,
            self._replays,
        )
        self._replays = self._pad_rows = self._rows = 0
