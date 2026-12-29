"""Per-process counts of DSpark verify steps by accept path, logged on one rank.

The block-verification path also accumulates, on the device, its realized accept
lengths next to the token-wise verifier's expected lengths on the same draft blocks.
The host reads those sums one log interval late from a pinned copy, so nothing here
synchronizes with the GPU. Each summary is also handed once to the next "Decode batch"
line (decode_log_suffix), the only line kept by log collectors that filter on it.
"""

from __future__ import annotations

import enum
import logging
import math
from typing import Optional

import msgspec
import torch

from sglang.kernels.ops.speculative.dspark.dspark_accept import (
    ACCEPT_STATS_SCALE,
    BlockVerifyStatsSink,
    num_block_verify_accept_stats,
)

logger = logging.getLogger(__name__)


class AcceptPath(enum.Enum):
    GREEDY = "greedy"
    SHARDED = "sharded"
    BLOCKWISE_REJECTION = "blockwise_rejection"
    BLOCK_VERIFICATION = "block_verification"
    TOKEN_SAMPLING = "token_sampling"


class DsparkAcceptStats:
    def __init__(
        self, *, gamma: int, log_interval: int, log_enabled: bool, device
    ) -> None:
        self._gamma = gamma
        self._log_interval = log_interval
        self._log_enabled = log_enabled
        self._verify_ct = 0
        self._mixed_step_ct = 0
        self._path_step_ct = {path: 0 for path in AcceptPath}
        self._path_row_ct = {path: 0 for path in AcceptPath}
        num_stats = num_block_verify_accept_stats(gamma)
        on_cuda = torch.device(device).type == "cuda"
        # Only the logging rank pays the per-step stats launch.
        self._block_verify_acc = (
            torch.zeros(num_stats, dtype=torch.int64, device=device)
            if log_enabled and on_cuda
            else None
        )
        self._host_acc = (
            torch.zeros(num_stats, dtype=torch.int64, pin_memory=True)
            if self._block_verify_acc is not None
            else None
        )
        self._host_acc_ready: Optional[torch.cuda.Event] = None
        # Steps whose accept ran in the sampling-accept CUDA-graph region, by how.
        self._region_replay_ct = 0
        self._region_eager_ct = 0
        self._decode_log_suffix: Optional[str] = None

    @property
    def collects_block_verify(self) -> bool:
        return self._block_verify_acc is not None

    def record(self, *, path: AcceptPath, bs: int, mixed: bool) -> None:
        self._verify_ct += 1
        self._path_step_ct[path] += 1
        self._path_row_ct[path] += bs
        self._mixed_step_ct += int(mixed)
        if self._log_enabled and self._verify_ct % self._log_interval == 0:
            self._log()

    def record_region_step(self, *, path: AcceptPath, bs: int, replayed: bool) -> None:
        """A step of the sampling-accept region (all sampled), replayed or run eagerly."""
        if replayed:
            self._region_replay_ct += 1
        else:
            self._region_eager_ct += 1
        self.record(path=path, bs=bs, mixed=False)

    def block_verify_sink(
        self, skip_rows: Optional[torch.Tensor]
    ) -> Optional[BlockVerifyStatsSink]:
        if self._block_verify_acc is None:
            return None
        return BlockVerifyStatsSink(acc=self._block_verify_acc, skip_rows=skip_rows)

    def decode_log_suffix(self) -> Optional[str]:
        """The newest summary, once; None until the next log interval."""
        suffix, self._decode_log_suffix = self._decode_log_suffix, None
        return suffix

    def _log(self) -> None:
        sampled_steps = self._verify_ct - self._path_step_ct[AcceptPath.GREEDY]
        block_share = self._path_step_ct[AcceptPath.BLOCK_VERIFICATION] / max(
            sampled_steps, 1
        )
        steps = ", ".join(f"{p.value}={n}" for p, n in self._path_step_ct.items())
        rows = ", ".join(f"{p.value}={n}" for p, n in self._path_row_ct.items())
        summary = self._block_verify_summary()
        logger.info(
            "DSpark accept paths: verify_ct=%d, steps {%s}, rows {%s}, mixed_steps=%d, "
            "block_verification share of sampled steps=%.4f, sampling-accept region "
            "replays=%d eager=%d%s",
            self._verify_ct,
            steps,
            rows,
            self._mixed_step_ct,
            block_share,
            self._region_replay_ct,
            self._region_eager_ct,
            "" if summary is None else "; " + summary.long,
        )
        # Keys stay clear of the "accept len:" / "accept rate:" fields of that line.
        self._decode_log_suffix = (
            f"dspark-paths: sampled={sampled_steps} bv-share={block_share:.4f} "
            f"bwr={self._path_step_ct[AcceptPath.BLOCKWISE_REJECTION]} "
            f"region-replays={self._region_replay_ct} "
            f"region-eager={self._region_eager_ct}"
            + ("" if summary is None else " " + summary.short)
        )
        self._snapshot_block_verify_acc()

    def _snapshot_block_verify_acc(self) -> None:
        if self._block_verify_acc is None:
            return
        self._host_acc.copy_(self._block_verify_acc, non_blocking=True)
        self._host_acc_ready = torch.cuda.Event()
        self._host_acc_ready.record()

    def _block_verify_summary(self) -> Optional[_BlockVerifySummary]:
        # Reads the copy issued one log interval ago; it has long completed.
        if self._host_acc_ready is None or not self._host_acc_ready.query():
            return None
        values = [v / ACCEPT_STATS_SCALE for v in self._host_acc.tolist()]
        num_rows = values[0]
        if num_rows < 1:
            return None
        gamma = self._gamma
        realized = values[1] / num_rows
        token_wise = values[2] / num_rows
        mean_diff = realized - token_wise
        var_diff = max(values[3] / num_rows - mean_diff * mean_diff, 0.0)
        diff_se = math.sqrt(var_diff / num_rows)
        # accept_length counts the bonus token: correct drafts + 1.
        gain = (realized + 1.0) / (token_wise + 1.0) - 1.0
        gain_se = diff_se / (token_wise + 1.0)
        per_position = ",".join(f"{v / num_rows:.3f}" for v in values[4 : 4 + gamma])
        hist = ",".join(
            f"{v / num_rows:.3f}" for v in values[4 + gamma : 5 + 2 * gamma]
        )
        return _BlockVerifySummary(
            long=(
                f"block-verify sampled rows={int(num_rows)}, correct drafts "
                f"realized={realized:.4f} token-wise expected={token_wise:.4f} "
                f"(diff {mean_diff:+.4f} +- {diff_se:.4f} se), accept_length gain "
                f"{gain * 100:+.2f}% +- {gain_se * 100:.2f}% se, per-position "
                f"min(1,p/q)=[{per_position}], realized correct drafts hist=[{hist}]"
            ),
            short=(
                f"bv-rows={int(num_rows)} bv-realized={realized:.4f} "
                f"bv-tokenwise={token_wise:.4f} bv-gain={gain * 100:+.2f}% "
                f"bv-gain-se={gain_se * 100:.2f}% bv-min1pq=[{per_position}] "
                f"bv-hist=[{hist}]"
            ),
        )


class _BlockVerifySummary(msgspec.Struct, frozen=True):
    long: str
    short: str
