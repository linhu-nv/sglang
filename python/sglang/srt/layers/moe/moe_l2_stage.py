"""Stage the next MoE layer's predicted hot routed experts into persisting L2 during the combine.

Under ``SGLANG_OPT_MOE_L2_EXPERT_STAGE`` every decode / target-verify call of a ring MoE layer forks a
side stream at its combine, a PCIe-bound window that leaves DRAM idle, and launches one
``moe_l2_stage`` kernel there. The kernel records the local slots this call computed (its top slots
become the layer's prediction for the next step) and prefetches the next ring layer's predicted slots
with ``evict_last`` into a persisting L2 set-aside, which keeps them through the next layer's
attention traffic until its Humming GEMMs read them. The last ring layer joins the side stream back.
Under ``SGLANG_OPT_MOE_L2_DISPATCH_STAGE`` the same side stream also forks after each ring layer's
router and stages, during the PCIe-bound row push and receive, the local slots this rank's own rows
route to that have no replica elsewhere (this rank computes them in this call), W13 first, minus the
combine stage's slots. A prefetch returns no data, so outputs do not depend on what is staged.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Row capacity of the per-layer tables; rows are assigned in registration order.
_MAX_LAYERS = 128
# The RTX 6000D's maximum set-aside (cudaDevAttrMaxPersistingL2CacheSize).
_SET_ASIDE_BYTES = 70 << 20
# Decode lines this close to a toggle switch are labeled mix: the host runs ahead of the GPU.
_TOGGLE_GUARD_NS = 200_000_000
_TOGGLE_MODES = ("off", "A", "AB")


def is_enabled() -> bool:
    return envs.SGLANG_OPT_MOE_L2_EXPERT_STAGE.get()


def _expert_major_tensors(layer, num_slots: int) -> tuple[list[torch.Tensor], int]:
    """The Humming weight tensors of ``layer`` whose slot ``s`` is one contiguous block, W13 first,
    and how many of them are W13."""
    out = []
    num_w13 = 0
    for prefix in ("w13_", "w2_"):
        for name, param in layer.named_parameters(recurse=False):
            if (
                name.startswith(prefix)
                and param.dim() >= 2
                and param.shape[0] == num_slots
                and param.is_contiguous()
                and param.is_cuda
            ):
                out.append(param)
                num_w13 += prefix == "w13_"
    return out, num_w13


class _Stager:
    def __init__(
        self,
        *,
        device: torch.device,
        num_tensors: int,
        num_w13_tensors: int,
        num_slots: int,
        per_slot_bytes: int,
        ring: Optional[tuple[int, int, int]],
    ):
        from sglang.kernels.ops.moe.moe_l2_stage import (
            MOE_L2_STAGE_MAX_K,
            MOE_L2_STAGE_NUM_STATS,
            _moe_l2_stage_module,
            globaltimer_offset_ns,
            set_persisting_l2_limit,
        )

        # Compile at load, never inside a graph capture.
        _moe_l2_stage_module()

        self.device = device
        self.num_tensors = num_tensors
        self.num_w13_tensors = num_w13_tensors
        self.num_slots = num_slots
        self.per_slot_bytes = per_slot_bytes
        self.num_blocks = max(1, envs.SGLANG_OPT_MOE_L2_EXPERT_STAGE_CTAS.get())
        # (ep_rank, ep_size, num_local_primary) of the ring layout; the dispatch stage needs it.
        self.ring = ring
        self.dispatch = envs.SGLANG_OPT_MOE_L2_DISPATCH_STAGE.get() and ring is not None
        self.dispatch_budget_bytes = int(envs.SGLANG_OPT_MOE_L2_DISPATCH_STAGE_MB.get() * 1e6)
        self.dispatch_blocks = max(1, envs.SGLANG_OPT_MOE_L2_DISPATCH_STAGE_CTAS.get())
        self.dispatch_deadline_ns = envs.SGLANG_OPT_MOE_L2_DISPATCH_STAGE_DEADLINE_US.get() * 1000
        toggle_s = envs.SGLANG_OPT_MOE_L2_STAGE_TOGGLE_S.get()
        self.toggle_period_ns = int(toggle_s * 1e9) if toggle_s > 0 else 0
        # Kernels read the GPU timer; host time = timer - offset, the same windows on every rank.
        self.toggle_offset_ns = (
            globaltimer_offset_ns(device) if self.toggle_period_ns > 0 else 0
        )
        self.budget_bytes = int(envs.SGLANG_OPT_MOE_L2_EXPERT_STAGE_MB.get() * 1e6)
        self.k = max(1, min(MOE_L2_STAGE_MAX_K, math.ceil(self.budget_bytes / per_slot_bytes)))
        self.demote = envs.SGLANG_OPT_MOE_L2_EXPERT_STAGE_DEMOTE.get()
        self.touch = envs.SGLANG_OPT_MOE_L2_EXPERT_STAGE_TOUCH.get()
        self.deadline_ns = envs.SGLANG_OPT_MOE_L2_EXPERT_STAGE_DEADLINE_US.get() * 1000
        self.set_aside_bytes = set_persisting_l2_limit(_SET_ASIDE_BYTES, device.index)
        self.spans = torch.zeros(
            (_MAX_LAYERS, num_tensors, 2), dtype=torch.int64, device=device
        )
        self.predicted = torch.full(
            (_MAX_LAYERS, self.k), -1, dtype=torch.int32, device=device
        )
        self.staged = torch.full_like(self.predicted, -1)
        self.touched = torch.zeros(_MAX_LAYERS, dtype=torch.int64, device=device)
        self.stats = torch.zeros(MOE_L2_STAGE_NUM_STATS, dtype=torch.int64, device=device)
        self.no_ids = torch.empty(0, dtype=torch.int32, device=device)
        self.stream = torch.cuda.Stream(device=device)
        # id(FusedMoE) -> row; row -> layer_id.
        self.rows: dict[int, int] = {}
        self.layer_ids: list[int] = []
        self.next_row: Optional[list[int]] = None
        # Routing ids the side stream still reads; released at the join.
        self.pending_ids: list[torch.Tensor] = []
        self.forked = False
        self.log = _StatsLog(self.stats)
        self.toggle_label = (
            _ToggleLabel(self.toggle_period_ns) if self.toggle_period_ns > 0 else None
        )

    def register(self, layer, tensors: list[torch.Tensor]) -> None:
        row = len(self.layer_ids)
        if row >= _MAX_LAYERS or len(tensors) != self.num_tensors:
            logger.warning(
                "moe-l2-stage: layer %s not staged (%d tensors, %d rows used)",
                layer.layer_id,
                len(tensors),
                row,
            )
            return
        table = torch.tensor(
            [[t.data_ptr(), t[0].numel() * t.element_size()] for t in tensors],
            dtype=torch.int64,
        )
        self.spans[row].copy_(table)
        self.rows[id(layer)] = row
        self.layer_ids.append(layer.layer_id)
        self.next_row = None

    def _resolve_next_rows(self) -> list[int]:
        order = sorted(range(len(self.layer_ids)), key=lambda r: self.layer_ids[r])
        nxt = [-1] * len(self.layer_ids)
        alternate = envs.SGLANG_OPT_MOE_L2_EXPERT_STAGE_ALTERNATE.get()
        for a, b in zip(order, order[1:]):
            if not (alternate and self.layer_ids[b] % 2):
                nxt[a] = b
        logger.info(
            "moe-l2-stage: on set-aside %.1f MiB budget %.1f MB k %d layers %d (%d..%d) demote %d "
            "touch %d alternate %d ctas %d deadline_us %d",
            self.set_aside_bytes / 2**20,
            self.budget_bytes / 1e6,
            self.k,
            len(order),
            self.layer_ids[order[0]],
            self.layer_ids[order[-1]],
            int(self.demote),
            int(self.touch),
            int(alternate),
            self.num_blocks,
            self.deadline_ns // 1000,
        )
        if self.dispatch:
            ep_rank, ep_size, num_local_primary = self.ring
            logger.info(
                "moe-l2-stage: dispatch-window on (ctas=%d,deadline_us=%d,budget_mb=%.1f,"
                "w13_tensors=%d,ep_rank=%d,ep=%d,primaries=%d)",
                self.dispatch_blocks,
                self.dispatch_deadline_ns // 1000,
                self.dispatch_budget_bytes / 1e6,
                self.num_w13_tensors,
                ep_rank,
                ep_size,
                num_local_primary,
            )
        if self.toggle_period_ns > 0:
            logger.info(
                "moe-l2-stage: toggle on period_s %.1f offset_ns %d",
                self.toggle_period_ns / 1e9,
                self.toggle_offset_ns,
            )
        return nxt

    def stage(self, row: int, ids: Optional[torch.Tensor]) -> bool:
        """Launch the record of ``row`` and the stage of the next ring layer; True when the
        caller must join after its combine (``row`` is the last ring layer)."""
        from sglang.kernels.ops.moe.moe_l2_stage import moe_l2_stage

        if self.next_row is None:
            self.next_row = self._resolve_next_rows()
        nxt = self.next_row[row]
        if ids is not None:
            ids = ids.reshape(-1)
            if ids.dtype != torch.int32 or not ids.is_contiguous():
                ids = ids.to(torch.int32).contiguous()
        main = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(main)
        with torch.cuda.stream(self.stream):
            moe_l2_stage(
                spans=self.spans,
                predicted=self.predicted,
                staged=self.staged,
                touched=self.touched,
                ids=ids if ids is not None else self.no_ids,
                stats=self.stats,
                record_layer=row if ids is not None else -1,
                stage_layer=nxt,
                demote_layer=row if self.demote else -1,
                budget_bytes=self.budget_bytes,
                deadline_ns=self.deadline_ns,
                num_slots=self.num_slots,
                num_blocks=self.num_blocks,
                touch=self.touch,
                toggle_period_ns=self.toggle_period_ns,
                toggle_offset_ns=self.toggle_offset_ns,
            )
        if ids is not None:
            self.pending_ids.append(ids)
        self.forked = True
        return nxt < 0

    def stage_dispatch(
        self,
        row: int,
        ids: torch.Tensor,
        real_rows: Optional[torch.Tensor],
        row_rank: int,
    ) -> None:
        """Fork after ``row``'s router: stage the exact local slots of this rank's own rows
        (``ids`` int32 [rows, top_k] global ids) while the row push and receive run."""
        from sglang.kernels.ops.moe.moe_l2_stage import moe_l2_own_row_stage

        if self.next_row is None:
            self.next_row = self._resolve_next_rows()
        ep_rank, ep_size, num_local_primary = self.ring
        main = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(main)
        with torch.cuda.stream(self.stream):
            moe_l2_own_row_stage(
                spans=self.spans,
                staged=self.staged,
                ids=ids,
                stats=self.stats,
                real_rows=real_rows,
                layer=row,
                row_rank=row_rank,
                ep_rank=ep_rank,
                ep_size=ep_size,
                num_local_primary=num_local_primary,
                num_w13_tensors=self.num_w13_tensors,
                num_slots=self.num_slots,
                budget_bytes=self.dispatch_budget_bytes,
                deadline_ns=self.dispatch_deadline_ns,
                num_blocks=self.dispatch_blocks,
                toggle_period_ns=self.toggle_period_ns,
                toggle_offset_ns=self.toggle_offset_ns,
            )
        self.pending_ids.append(ids)
        self.forked = True

    def join(self) -> None:
        if not self.forked:
            return
        torch.cuda.current_stream(self.device).wait_stream(self.stream)
        self.pending_ids.clear()
        self.forked = False


class _StatsLog:
    """Device counters; the logging rank reads them one interval late from a pinned copy."""

    def __init__(self, device_stats: torch.Tensor) -> None:
        self.device_stats = device_stats
        # Explicit cpu: built under a CUDA default-device context during model load.
        self.host = torch.zeros(
            device_stats.numel(), dtype=torch.int64, device="cpu", pin_memory=True
        )
        self.ready: Optional[torch.cuda.Event] = None
        self.last = [0] * device_stats.numel()
        self.num_reports = 0

    def suffix(self) -> str:
        self.num_reports += 1
        if self.num_reports % envs.SGLANG_MOE_EP_TOUCH_BALANCE_LOG_INTERVAL.get():
            return ""
        text = self._summary()
        self.host.copy_(self.device_stats, non_blocking=True)
        self.ready = torch.cuda.Event()
        self.ready.record()
        return text

    def _summary(self) -> str:
        if self.ready is None or not self.ready.query():
            return ""
        now = self.host.tolist()
        d = [a - b for a, b in zip(now, self.last)]
        self.last = now
        recorded, checked, hits, planned, issued, stages = d[:6]
        d_calls, d_planned, d_issued, d_found, d_slots = d[7:12]
        if stages <= 0 and d_calls <= 0:
            return ""
        text = (
            f", moe-l2-stage: on stages={stages} staged_mb={planned / max(stages, 1) / 1e6:.1f} "
            f"issued={issued / max(planned, 1):.3f} records={recorded} "
            f"hit={hits / max(checked, 1):.3f} issued_A={issued / max(stages, 1) / 1e6:.1f}"
        )
        if d_calls > 0:
            text += (
                f" dstages={d_calls} own_row={d_found / d_calls:.1f} "
                f"own_staged={d_slots / d_calls:.2f} planned_B={d_planned / d_calls / 1e6:.1f} "
                f"issued_B={d_issued / d_calls / 1e6:.1f}"
            )
        modes = d[12:15]
        if any(modes):
            text += " modes=" + "/".join(str(m) for m in modes)
        return text


class _ToggleLabel:
    """Names the toggle window a decode line's interval fell in (off / A / AB), mix across a switch."""

    def __init__(self, period_ns: int) -> None:
        self.period_ns = period_ns
        self.last: Optional[int] = None

    def suffix(self) -> str:
        now = time.time_ns()
        last, self.last = self.last, now
        if last is None:
            return ", l2stage=mix"
        a = (last - _TOGGLE_GUARD_NS) // self.period_ns
        b = (now + _TOGGLE_GUARD_NS) // self.period_ns
        if a != b:
            return ", l2stage=mix"
        return f", l2stage={_TOGGLE_MODES[a % 3]}"


_STAGER: Optional[_Stager] = None


def register_layer(layer) -> None:
    """Record ``layer``'s expert-major Humming weights for staging; ring (target) layers only."""
    global _STAGER
    if not is_enabled():
        return
    dispatcher = layer.dispatcher
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher

    if not isinstance(dispatcher, StandardDispatcher) or dispatcher.ring_layout is None:
        return
    num_slots = layer.num_local_experts
    tensors, num_w13 = _expert_major_tensors(layer, num_slots)
    if not tensors:
        logger.warning("moe-l2-stage: layer %s has no expert-major weights", layer.layer_id)
        return
    ring = dispatcher.ring_layout
    ring_key = (dispatcher.moe_ep_rank, ring.ep_size, ring.num_local_primary)
    if _STAGER is None:
        _STAGER = _Stager(
            device=tensors[0].device,
            num_tensors=len(tensors),
            num_w13_tensors=num_w13,
            num_slots=num_slots,
            per_slot_bytes=sum(t[0].numel() * t.element_size() for t in tensors),
            ring=ring_key,
        )
    if _STAGER.dispatch and (_STAGER.ring != ring_key or _STAGER.num_w13_tensors != num_w13):
        logger.warning("moe-l2-stage: layer %s ring differs; dispatch stage off", layer.layer_id)
        _STAGER.dispatch = False
    _STAGER.register(layer, tensors)


def row_for(moe, forward_batch) -> Optional[int]:
    """The staging row of ``moe``'s routed experts in this forward, None when it does not stage."""
    if _STAGER is None:
        return None
    mode = forward_batch.forward_mode
    if not (mode.is_decode() or mode.is_target_verify()):
        return None
    return _STAGER.rows.get(id(moe.experts))


def stage(row: int, ids: Optional[torch.Tensor]) -> bool:
    return _STAGER.stage(row, ids)


def stages_dispatch() -> bool:
    return _STAGER is not None and _STAGER.dispatch


def stage_dispatch(
    row: int, ids: torch.Tensor, real_rows: Optional[torch.Tensor], row_rank: int
) -> None:
    _STAGER.stage_dispatch(row, ids, real_rows, row_rank)


def join() -> None:
    if _STAGER is not None:
        _STAGER.join()


def log_suffix() -> str:
    if _STAGER is None:
        return ""
    text = _STAGER.log.suffix()
    if _STAGER.toggle_label is not None:
        text += _STAGER.toggle_label.suffix()
    return text
