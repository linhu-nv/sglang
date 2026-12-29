"""Ring EP replica layout and per-call touch balancing for StandardDispatcher.

Without an a2a backend every EP rank runs the routed MoE over the same gathered
rows and the combine reduce-scatter waits for the rank that streamed the most
expert weights. Under ``SGLANG_OPT_MOE_EP_TOUCH_BALANCE`` each rank also holds one
replica of one expert of every other rank (``ep * (ep - 1)`` redundant experts),
and every MoE call moves touched replicated experts off the busiest ranks
(``moe.ep_touch_balance_local_ids``). Each route still runs on exactly one rank.
"""

from __future__ import annotations

import logging
from typing import Optional

import msgspec
import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Must match NUM_TOUCH_BALANCE_STATS and _TOUCH_COST in
# kernels/kda_kernels/moe_ep_touch_balance_triton.py (stats: calls, moved items,
# ep * (max - mean) load before / after, total cost, touched, routes, steps).
_NUM_STATS = 8
_TOUCH_COST = 4


class RingLayout(msgspec.Struct, frozen=True):
    ep_size: int
    num_local_primary: int

    @property
    def num_logical(self) -> int:
        return self.ep_size * self.num_local_primary

    @property
    def num_physical(self) -> int:
        return self.num_logical + self.ep_size * (self.ep_size - 1)

    @property
    def scratch_numel(self) -> int:
        # Must match touch_balance_scratch: an [ep, next_pow2(local + ep)] histogram.
        local_pad = 1 << (self.num_local_primary + self.ep_size - 1).bit_length()
        return self.ep_size * local_pad


def is_enabled() -> bool:
    return envs.SGLANG_OPT_MOE_EP_TOUCH_BALANCE.get()


def ring_layout_or_none(
    *, num_logical: int, num_physical: int, ep_size: int
) -> Optional[RingLayout]:
    """The ring layout when the flag is on, None when it is off; raises when the flag
    is on but the deployment cannot run the ring."""
    if not is_enabled():
        return None
    from sglang.srt.runtime_context import get_exec

    moe = get_exec().moe
    problems = []
    if moe.moe_a2a_backend != "none":
        problems.append(f"--moe-a2a-backend none (got {moe.moe_a2a_backend})")
    if moe.enable_eplb:
        problems.append("no --enable-eplb")
    if moe.ep_dispatch_algorithm is not None:
        problems.append(f"no --ep-dispatch-algorithm (got {moe.ep_dispatch_algorithm})")
    if ep_size < 2 or ep_size & (ep_size - 1):
        problems.append(f"a power-of-two ep size >= 2 (got {ep_size})")
    elif ep_size > 8:
        problems.append(f"an ep size <= 8, so the moved-item mask fits 64 bits (got {ep_size})")
    elif num_logical % (ep_size * ep_size) or num_logical // ep_size < ep_size:
        problems.append(f"{num_logical} experts split into a multiple of {ep_size} per rank")
    if num_physical != num_logical + ep_size * (ep_size - 1):
        problems.append(
            f"--ep-num-redundant-experts {ep_size * (ep_size - 1)} "
            f"(got {num_physical - num_logical})"
        )
    if problems:
        # Fail fast: a silently stock layout would measure nothing.
        raise ValueError(
            "SGLANG_OPT_MOE_EP_TOUCH_BALANCE is set but needs " + ", ".join(problems)
        )
    return RingLayout(ep_size=ep_size, num_local_primary=num_logical // ep_size)


def ring_physical_to_logical_map(layout: RingLayout) -> torch.Tensor:
    """[num_physical] logical id per physical slot; rank r owns slots
    [r * (local + ep - 1), (r + 1) * (local + ep - 1)).

    Rank r: slots [0, local) hold its primaries r * local + c; slot local + j holds,
    for the j-th other rank p in ascending order, p's expert (r - p - 1) % ep.
    """
    ep, local = layout.ep_size, layout.num_local_primary
    out = []
    for r in range(ep):
        out.extend(r * local + c for c in range(local))
        for j in range(ep - 1):
            p = j if j < r else j + 1
            out.append(p * local + (r - p - 1) % ep)
    # Explicit cpu: model construction runs under a CUDA default-device context.
    return torch.tensor(out, dtype=torch.int64, device="cpu")


def layout_for_layer(num_experts: int, ep_size: int) -> Optional[RingLayout]:
    """The ring layout when this MoE layer holds its replicas, else None (draft
    layers and layers outside the expert-location metadata keep the plain map)."""
    if not is_enabled() or ep_size < 2:
        return None
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata

    metadata = get_global_expert_location_metadata()
    if metadata is None or metadata.num_physical_experts != num_experts:
        return None
    layout = ring_layout_or_none(
        num_logical=metadata.num_logical_experts,
        num_physical=num_experts,
        ep_size=ep_size,
    )
    if layout is not None:
        _check_ring_placement(metadata.physical_to_logical_map_cpu, layout)
    return layout


_CHECKED_PLACEMENTS: set = set()


def _check_ring_placement(physical_to_logical_map_cpu: torch.Tensor, layout) -> None:
    """Raise unless every layer's placement is the ring map: the kernel derives slots
    from the ring convention, so any other map would run the wrong expert weights."""
    key = (id(physical_to_logical_map_cpu), layout)
    if key in _CHECKED_PLACEMENTS:
        return
    ring = ring_physical_to_logical_map(layout)
    bad = [
        layer
        for layer in range(physical_to_logical_map_cpu.shape[0])
        if not torch.equal(physical_to_logical_map_cpu[layer].to(torch.int64), ring)
    ]
    if bad:
        raise ValueError(
            f"SGLANG_OPT_MOE_EP_TOUCH_BALANCE needs the ring expert placement "
            f"(trivial --init-expert-location), but layers {bad[:8]} differ"
        )
    _CHECKED_PLACEMENTS.add(key)
    logger.info(
        "ep-touch-balance ring layout active: ep=%d, %d primary + %d replica experts "
        "per rank, %d layers",
        layout.ep_size,
        layout.num_local_primary,
        layout.ep_size - 1,
        physical_to_logical_map_cpu.shape[0],
    )


class _Stats:
    """Device counters summed over every ring layer's calls; one rank logs them one
    interval late from a pinned copy, so logging never waits on the GPU."""

    def __init__(self) -> None:
        self.device_acc: Optional[torch.Tensor] = None
        self._host_acc: Optional[torch.Tensor] = None
        self._host_ready: Optional[torch.cuda.Event] = None
        self._last = [0] * _NUM_STATS
        self._num_reports = 0

    def acc_for(self, device: torch.device) -> torch.Tensor:
        if self.device_acc is None:
            self.device_acc = torch.zeros(_NUM_STATS, dtype=torch.int64, device=device)
            # Explicit cpu: built during model construction, under a CUDA
            # default-device context that pin_memory=True alone would inherit.
            self._host_acc = torch.zeros(
                _NUM_STATS, dtype=torch.int64, device="cpu", pin_memory=True
            )
        return self.device_acc

    def log_suffix(self, ep_size: int) -> str:
        if self.device_acc is None:
            return ""
        self._num_reports += 1
        if self._num_reports % envs.SGLANG_MOE_EP_TOUCH_BALANCE_LOG_INTERVAL.get():
            return ""
        suffix = self._summary(ep_size)
        self._host_acc.copy_(self.device_acc, non_blocking=True)
        self._host_ready = torch.cuda.Event()
        self._host_ready.record()
        return suffix

    def _summary(self, ep_size: int) -> str:
        if self._host_ready is None or not self._host_ready.query():
            return ""
        now = self._host_acc.tolist()
        delta = [a - b for a, b in zip(now, self._last)]
        self._last = now
        calls = delta[0]
        if calls <= 0:
            return ""
        # Stats 2/3 hold ep * (max - mean) load in cost units; 4 = touch cost.
        unit = calls * ep_size * _TOUCH_COST
        return (
            f", ep-touch-balance calls={calls} moves/call={delta[1] / calls:.2f} "
            f"max-mean experts pre={delta[2] / unit:.2f} post={delta[3] / unit:.2f} "
            f"touched/rank={delta[5] / (calls * ep_size):.1f} "
            f"routes/call={delta[6] / calls:.0f} steps/call={delta[7] / calls:.2f}"
        )


_STATS = _Stats()


def stats_acc(device: torch.device) -> torch.Tensor:
    return _STATS.acc_for(device)


def log_suffix(ep_size: int) -> str:
    """Counters since the previous logged interval, for the decode stats line."""
    return _STATS.log_suffix(ep_size)
