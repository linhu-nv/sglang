"""Sparse-row FP8 push dispatch for the SM120 attention-DP x EP8 MoE input gather.

Replaces the b12x all-gather of the routed-MoE input where every rank routed its own rows
first: a row goes only to the ranks owning one of its experts (about 55% of them under top-6 of
384 over 8 ranks), is quantized once, and DP pad rows are not sent at all. Receivers get local
expert ids with the rows, so they skip the router. Below b12x's 2-island minimum the rows go
flat (straight to every owner); from it up through the 2x4 island tree. Under the ring EP touch
balance (``ring``) every row goes flat to its candidate owners (homes and replica holders of its
experts) and every rank receives every real row's global ids, from which the balance picks the
running rank of each route exactly as on the dense path. Per row-count bucket the startup timing
keeps b12x unless the sparse path is faster. The kernels and the
receive-region protocol live in ``sglang/kernels/jit/csrc/distributed/sparse_row_dispatch.cuh``.
Callers must separate two calls with a collective every rank enters (the MoE combine).

The synthetic sources, the expected delivery and its checks are module functions of
(rank, m), so a single process can run the startup checks for all 8 ranks
(``test/registered/kernels/ops/communication/test_sparse_row_dispatch.py``).
"""

from __future__ import annotations

import ctypes
import logging
import math
from typing import Callable

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

# The kernels' fixed shape (sparse_row_dispatch.cuh): 8 ranks, rows of 5120 bf16.
_WORLD = 8
_ROW_ELEMS = 5120
# Rows per rank the startup table measures; a call uses its nearest bucket in log space.
# Decode verify runs 6 rows per request, so the small buckets are graph batch sizes 1-12.
_TIMING_ROWS = (6, 12, 18, 24, 36, 48, 72, 96, 144, 192, 288, 384)
# Arbitrary margin so timing noise cannot flip a bucket onto the sparse path.
_MIN_SPEEDUP = 1.10
_TIMING_REPS = 20
_STRESS_CALLS = 1000
# Serving waits: that long means a peer died or the protocol broke.
_WAIT_TIMEOUT_NS = 300 * 10**9
# Startup waits: every call there sits right behind an all-gather, so peers are close.
_CHECK_TIMEOUT_NS = 5 * 10**9
# DP MAX_LEN pad rows at the tail of every rank's rows at high load (~8%).
_PAD_ROW_FRACTION = 0.08
# The routing the startup check and timing model, and the only one admitted:
# DeepSeek-V4 target MoE layers (384 routed experts, top-6). Draft layers differ.
CHECKED_NUM_EXPERTS = 384
CHECKED_TOP_K = 6
_FP8_MAX = 448.0
# One rounding tie resolved the other way costs a row ~1e-3 of rel-L2 at typical
# magnitudes; a stale, missing or misplaced row scores about 1.
_MAX_ROW_REL_L2 = 2e-3
# The decode log line is comma-separated, so a startup failure is reported there on one
# line without commas, cut to this length.
_MAX_REASON_CHARS = 200

_status = ""
_graph_dispatches = {"dense": 0, "sparse": 0}
# Dense captures by the first predicate that kept them off the sparse path (sparse_dispatch.py).
_graph_rejects: dict[str, int] = {}


def get_sparse_dispatch_status() -> str:
    """One-line activation state for the decode log; empty when the path was never built."""
    if not any(_graph_dispatches.values()):
        return _status
    counts = " ".join(f"{k} {n}" for k, n in _graph_dispatches.items())
    status = f"{_status} graphs [{counts}]"
    if _graph_rejects:
        rejects = " ".join(f"{k} {n}" for k, n in sorted(_graph_rejects.items()))
        status += f" reject [{rejects}]"
    return status


def set_sparse_dispatch_status(status: str) -> None:
    global _status
    _status = status


def failure_status(exc: BaseException) -> str:
    """``off (<cause>)`` for a dispatch that failed to start: one line, no commas."""
    text = str(exc) if isinstance(exc, StartupError) else f"{type(exc).__name__}: {exc}"
    reason = " ".join(text.split()).replace(",", ";")
    if len(reason) > _MAX_REASON_CHARS:
        reason = reason[: _MAX_REASON_CHARS - 3] + "..."
    return f"off ({reason})"


def note_graph_dispatch(*, reject: str | None) -> None:
    """Count a MoE input gather captured into a CUDA graph: sparse when ``reject`` is None,
    else dense under ``reject``, the first predicate that kept it off the sparse path."""
    if not torch.cuda.is_current_stream_capturing():
        return
    if reject is None:
        _graph_dispatches["sparse"] += 1
        return
    _graph_dispatches["dense"] += 1
    _graph_rejects[reject] = _graph_rejects.get(reject, 0) + 1


class StartupError(RuntimeError):
    """A startup stage failed on some rank; the message names the stage and the rank."""


class SparseRowDispatchRank:
    """One rank's launches of the push, proxy and receive kernels over the mapped regions.

    Owns no process group: ``pointers`` are every rank's region as mapped in this process,
    so a single process holding 8 regions can drive all 8 ranks phase by phase.
    """

    def __init__(
        self, *, rank: int, pointers: list[int], max_rows: int, device: torch.device
    ) -> None:
        self.rank = rank
        self.max_rows = max_rows
        self.experts_per_rank = CHECKED_NUM_EXPERTS // len(pointers)
        self.local_base = pointers[rank]
        self.bases = torch.tensor(pointers, dtype=torch.int64, device=device)
        # u32 error word the waits OR a bit into on timeout (int32 holds the same bits).
        self.err = torch.zeros((1,), dtype=torch.int32, device=device)

    def push(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        real_rows_ptr: int,
    ) -> None:
        from sglang.kernels.ops.communication.sparse_row_dispatch import (
            sparse_row_dispatch_push,
        )

        sparse_row_dispatch_push(
            x,
            ids,
            weights,
            real_rows_ptr,
            self.bases,
            self.rank,
            self.max_rows,
            self.experts_per_rank,
        )

    def flat_push(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        real_rows_ptr: int,
        *,
        ring: bool,
    ) -> None:
        from sglang.kernels.ops.communication.sparse_row_dispatch import (
            sparse_row_dispatch_flat_push,
        )

        sparse_row_dispatch_flat_push(
            x,
            ids,
            weights,
            real_rows_ptr,
            self.bases,
            self.rank,
            self.max_rows,
            self.experts_per_rank,
            ring,
        )

    def proxy(self, m: int, timeout_ns: int) -> None:
        from sglang.kernels.ops.communication.sparse_row_dispatch import (
            sparse_row_dispatch_proxy,
        )

        sparse_row_dispatch_proxy(
            self.bases,
            self.local_base,
            m,
            self.rank,
            self.max_rows,
            timeout_ns,
            self.err.data_ptr(),
        )

    def receive(
        self,
        out: torch.Tensor,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        real_rows_ptr: int,
        timeout_ns: int,
        *,
        ring: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from sglang.kernels.ops.communication.sparse_row_dispatch import (
            sparse_row_dispatch_receive,
        )

        m, top_k = ids.shape
        out_ids = torch.empty(
            (self.bases.numel() * m, top_k), dtype=torch.int32, device=x.device
        )
        out_w = torch.empty(
            (self.bases.numel() * m, top_k), dtype=torch.float32, device=x.device
        )
        sparse_row_dispatch_receive(
            out,
            out_ids,
            out_w,
            x,
            ids,
            weights,
            real_rows_ptr,
            self.local_base,
            self.rank,
            self.max_rows,
            self.experts_per_rank,
            timeout_ns,
            self.err.data_ptr(),
            ring=ring,
        )
        return out_ids, out_w

    def launch(
        self,
        out: torch.Tensor,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        real_rows_ptr: int,
        timeout_ns: int,
        *,
        flat: bool,
        ring: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One dispatch; ``ring`` needs ``flat`` (its out ids are the global ids)."""
        if flat:
            self.flat_push(x, ids, weights, real_rows_ptr, ring=ring)
        else:
            assert not ring, "the island schedule has no ring mode"
            self.push(x, ids, weights, real_rows_ptr)
            self.proxy(ids.shape[0], timeout_ns)
        return self.receive(
            out, x, ids, weights, real_rows_ptr, timeout_ns, ring=ring
        )

    def error_word(self) -> int:
        torch.cuda.synchronize(self.err.device)
        return int(self.err.item())


class SparseRowDispatch:
    """8-rank sparse-row MoE input dispatch over cudaIpc regions, admitted per row count."""

    def __init__(
        self,
        cpu_group,
        device: torch.device,
        world_size: int,
        *,
        reference,
        admit_from: int = 0,
        ring: bool = False,
    ) -> None:
        """``admit_from`` > 0: every row count from it up takes the sparse path, whatever the
        timing says (SGLANG_OPT_SM120_MOE_SPARSE_DISPATCH_MIN_ROWS); it is self-checked too.
        ``ring``: the target MoE layers run the ring EP touch balance (SGLANG_OPT_MOE_EP_TOUCH_BALANCE)."""
        from sglang.kernels.ops.communication.sparse_row_dispatch import (
            SPARSE_ROW_DISPATCH_ROW_ELEMS,
            SPARSE_ROW_DISPATCH_WORLD,
        )

        assert (SPARSE_ROW_DISPATCH_WORLD, SPARSE_ROW_DISPATCH_ROW_ELEMS) == (
            _WORLD,
            _ROW_ELEMS,
        )
        if world_size != _WORLD:
            raise ValueError(f"sparse-row dispatch needs 8 ranks, got {world_size}")
        if reference.ts4 is None or reference.two_island_min_rows <= 0:
            raise ValueError("sparse-row dispatch needs b12x's 2-island all-gather")
        self.world_size = world_size
        self.row_elems = _ROW_ELEMS
        self.max_rows_per_rank = reference.max_rows_per_rank
        # Admission floor: the smallest timed bucket. The island schedule replaces b12x only
        # where b12x itself runs 2-island; ring mode always goes flat.
        self.min_rows = _TIMING_ROWS[0]
        self.island_min_rows = reference.two_island_min_rows
        self.ring = ring
        self.num_experts = CHECKED_NUM_EXPERTS
        self.top_k = CHECKED_TOP_K
        self.experts_per_rank = CHECKED_NUM_EXPERTS // world_size
        self.rank = dist.get_rank(group=cpu_group)
        self.device = device
        self.admit_from = admit_from
        self._cpu_group = cpu_group
        self._pointers: list[int] | None = None
        self._ranker: SparseRowDispatchRank | None = None
        self._admitted = [False] * (self.max_rows_per_rank + 1)
        set_sparse_dispatch_status("off (initializing)")

        self._run_collectively("load", _load_kernels)
        self._run_collectively("map", self._map_regions)
        self._run_collectively("self_check", self._self_check, reference)
        self._run_collectively("stress", self._stress, reference)
        local_times = self._run_collectively("timing", self._time_buckets, reference)
        self._run_collectively("timing", self._check_error_word)
        times = self._max_over_ranks(local_times)
        # The synthetic rows must not stay reserved before KV-cache sizing.
        torch.cuda.empty_cache()
        bucket_admitted = {
            m: t["dense"] >= _MIN_SPEEDUP * t["sparse"] for m, t in times.items()
        }
        self._admitted = _with_floor(
            _admitted_by_rows(bucket_admitted, self.min_rows, self.max_rows_per_rank),
            self.admit_from,
        )
        status = _format_status(
            times,
            bucket_admitted,
            admit_from=self.admit_from,
            schedules={m: self._schedule(m) for m in times},
        )
        set_sparse_dispatch_status(status)
        if self.rank == 0:
            logger.info("[moe-sparse-dispatch] %s", status)

    def _flat(self, num_rows: int) -> bool:
        return self.ring or num_rows < self.island_min_rows

    def _schedule(self, num_rows: int) -> str:
        if self.ring:
            return "ring"
        return "flat" if self._flat(num_rows) else "island"

    def _launch(self, out, x, ids, weights, real_rows_ptr: int, timeout_ns: int):
        return self._ranker.launch(
            out,
            x,
            ids,
            weights,
            real_rows_ptr,
            timeout_ns,
            flat=self._flat(x.shape[0]),
            ring=self.ring,
        )

    def admits(self, num_rows: int) -> bool:
        """Whether a dispatch of ``num_rows`` rows per rank takes the sparse path (rank-uniform)."""
        return 0 < num_rows <= self.max_rows_per_rank and self._admitted[num_rows]

    def dispatch(
        self,
        out: torch.Tensor,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        real_rows_ptr: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather into ``out`` [8m, 5120] the rows this rank owns an expert of; return their
        local ids [8m, top_k] int32 (-1 where not delivered) and weights [8m, top_k] fp32.
        Ring mode: the GLOBAL ids and weights of every real row instead (-1 / 0 for pad rows)."""
        return self._launch(out, x, ids, weights, real_rows_ptr, _WAIT_TIMEOUT_NS)

    def _run_collectively(self, stage: str, fn: Callable, *args):
        """Run a local step and return its result; if any rank raised, every rank raises
        a StartupError naming the stage and the first failing rank."""
        result, local_err = None, None
        try:
            result = fn(*args)
        except Exception as exc:  # noqa: BLE001 - re-raised below on every rank
            local_err = f"{type(exc).__name__}: {exc}"
        errors: list[str | None] = [None] * self.world_size
        dist.all_gather_object(errors, local_err, group=self._cpu_group)
        failed = [(r, e) for r, e in enumerate(errors) if e is not None]
        if failed:
            self.close()
            rank, first = failed[0]
            more = f" (+{len(failed) - 1} more ranks)" if len(failed) > 1 else ""
            raise StartupError(f"{stage} rank {rank}{more}: {first}")
        return result

    def _check_error_word(self) -> None:
        err = self._ranker.error_word()
        if err:
            raise RuntimeError(f"a wait timed out (error word {err:#x})")

    def _map_regions(self) -> None:
        from sglang.kernels.ops.communication.sparse_row_dispatch import (
            sparse_row_dispatch_region_bytes,
        )
        from sglang.srt.distributed.device_communicators.cuda_wrapper import (
            CudaRTLibrary,
        )
        from sglang.srt.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )

        nbytes = sparse_row_dispatch_region_bytes(self.max_rows_per_rank)
        self._pointers = CustomAllreduce.create_shared_buffer(
            nbytes, group=self._cpu_group
        )
        # Tags must read "empty" before any peer pushes.
        lib = CudaRTLibrary()
        lib.cudaMemset(ctypes.c_void_p(self._pointers[self.rank]), 0, nbytes)
        lib.cudaDeviceSynchronize()
        dist.barrier(group=self._cpu_group)
        self._ranker = SparseRowDispatchRank(
            rank=self.rank,
            pointers=self._pointers,
            max_rows=self.max_rows_per_rank,
            device=self.device,
        )

    def _separate(self, reference) -> None:
        """The collective that must sit between two sparse calls (one-row b12x all-gather)."""
        inp = torch.zeros((1, _ROW_ELEMS), dtype=torch.bfloat16, device=self.device)
        out = torch.empty(
            (_WORLD, _ROW_ELEMS), dtype=torch.bfloat16, device=self.device
        )
        reference.all_gather(out, inp)

    def _self_check(self, reference) -> None:
        # Every rank issues the same collectives whatever it finds; failures raise at the end.
        errors = []
        for m in _check_rows(self.min_rows, self.max_rows_per_rank, self.admit_from):
            sources = synthetic_sources(m=m, device=self.device)
            x, ids, weights = sources[self.rank]
            real_rows = synthetic_real_rows_tensor(m=m, device=self.device)
            out = torch.full(
                (_WORLD * m, _ROW_ELEMS),
                float("nan"),
                dtype=torch.bfloat16,
                device=self.device,
            )
            self._separate(reference)
            out_ids, out_w = self._launch(
                out, x, ids, weights, real_rows.data_ptr(), _CHECK_TIMEOUT_NS
            )
            torch.cuda.synchronize(self.device)
            errors += delivery_errors(
                sources=sources,
                real_rows=synthetic_real_rows(m=m),
                rank=self.rank,
                out=out,
                out_ids=out_ids,
                out_w=out_w,
                ring=self.ring,
            )
        err = self._ranker.error_word()
        if err:
            errors.append(f"a wait timed out (error word {err:#x})")
        if errors:
            raise RuntimeError("; ".join(errors))

    def _stress(self, reference) -> None:
        """Back-to-back calls with only the separating all-gather between them must repeat bit
        for bit, at a flat row count and (outside ring mode) an island one."""
        rows = {min(48, self.max_rows_per_rank)}
        if not self.ring and self.island_min_rows <= self.max_rows_per_rank:
            rows.add(max(min(144, self.max_rows_per_rank), self.island_min_rows))
        for m in sorted(rows):
            self._stress_rows(reference, m)

    def _stress_rows(self, reference, m: int) -> None:
        x, ids, weights = synthetic_source(m=m, src=self.rank, device=self.device)
        real_rows = synthetic_real_rows_tensor(m=m, device=self.device)
        first = torch.zeros(
            (_WORLD * m, _ROW_ELEMS), dtype=torch.bfloat16, device=self.device
        )
        out = torch.zeros_like(first)
        self._separate(reference)
        first_ids, first_w = self._launch(
            first, x, ids, weights, real_rows.data_ptr(), _CHECK_TIMEOUT_NS
        )
        mismatches = torch.zeros((), dtype=torch.int64, device=self.device)
        for _ in range(_STRESS_CALLS):
            self._separate(reference)
            out_ids, out_w = self._launch(
                out, x, ids, weights, real_rows.data_ptr(), _CHECK_TIMEOUT_NS
            )
            mismatches += (out != first).sum() + (out_ids != first_ids).sum()
            mismatches += (out_w != first_w).sum()
        bad = mismatches.item()
        err = self._ranker.error_word()
        if bad or err:
            raise RuntimeError(
                f"m={m}: {bad} elements changed across {_STRESS_CALLS} repeated calls"
                f" (error word {err:#x})"
            )

    def _time_buckets(self, reference) -> torch.Tensor:
        """Per bucket, this rank's mean microseconds of the dense and the sparse path."""
        rows = _timing_rows(self.min_rows, self.max_rows_per_rank)
        times = torch.zeros((len(rows), 2), dtype=torch.float64)
        router = TimingRouter(rank=self.rank, device=self.device, ring=self.ring)
        for i, m in enumerate(rows):
            x, _, _ = synthetic_source(m=m, src=self.rank, device=self.device)
            real_rows = synthetic_real_rows_tensor(m=m, device=self.device)
            out = torch.empty(
                (_WORLD * m, _ROW_ELEMS), dtype=torch.bfloat16, device=self.device
            )
            dense, sparse = timing_calls(
                launcher=self._ranker,
                router=router,
                gather=reference.all_gather,
                x=x,
                out=out,
                real_rows_ptr=real_rows.data_ptr(),
                flat=self._flat(m),
                ring=self.ring,
            )
            times[i, 0] = self._time_path(reference, dense)
            times[i, 1] = self._time_path(reference, sparse)
        return times

    def _max_over_ranks(self, local_times: torch.Tensor) -> dict[int, dict[str, float]]:
        times = local_times.clone()
        dist.all_reduce(times, op=dist.ReduceOp.MAX, group=self._cpu_group)
        rows = _timing_rows(self.min_rows, self.max_rows_per_rank)
        table = {
            m: {"dense": times[i, 0].item(), "sparse": times[i, 1].item()}
            for i, m in enumerate(rows)
        }
        if self.rank == 0:
            for m, t in table.items():
                logger.info(
                    "[moe-sparse-dispatch] m=%d %s %.1f us dense %.1f us -> %s",
                    m,
                    self._schedule(m),
                    t["sparse"],
                    t["dense"],
                    "sparse" if t["dense"] >= _MIN_SPEEDUP * t["sparse"] else "dense",
                )
        return table

    def _time_path(self, reference, call) -> float:
        """Mean microseconds of ``call`` on this rank, each behind the separating all-gather."""
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(_TIMING_REPS)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(_TIMING_REPS)]
        for _ in range(3):
            self._separate(reference)
            call()
        for start, end in zip(starts, ends):
            self._separate(reference)
            start.record()
            call()
            end.record()
        torch.cuda.synchronize(self.device)
        return (
            1000.0 * sum(s.elapsed_time(e) for s, e in zip(starts, ends)) / _TIMING_REPS
        )

    def close(self) -> None:
        if self._pointers is not None:
            from sglang.srt.distributed.device_communicators.custom_all_reduce import (
                CustomAllreduce,
            )

            CustomAllreduce.free_shared_buffer(self._pointers, group=self._cpu_group)
            self._pointers = None
            self._ranker = None
        self._admitted = [False] * (self.max_rows_per_rank + 1)


def _load_kernels() -> None:
    from sglang.kernels.ops.communication.sparse_row_dispatch import (
        load_sparse_row_dispatch,
    )

    load_sparse_row_dispatch()


class TimingRouter:
    """The startup timing's model of a target MoE router: bf16 gate GEMM over the 384
    experts, softmax top-6, and the global-to-local id map the dense path runs after it
    (``ring``: the ring touch balance, which the sparse path also runs on its received ids)."""

    def __init__(self, *, rank: int, device: torch.device, ring: bool = False) -> None:
        self.rank = rank
        self.ring = ring
        self.scratch = None
        if ring:
            from sglang.srt.layers.moe.ep_touch_balance import RingLayout

            self.scratch = torch.zeros(
                RingLayout(
                    ep_size=_WORLD, num_local_primary=CHECKED_NUM_EXPERTS // _WORLD
                ).scratch_numel,
                dtype=torch.int32,
                device=device,
            )
        gen = torch.Generator(device=device).manual_seed(17)
        self.gate = (
            torch.randn((CHECKED_NUM_EXPERTS, _ROW_ELEMS), generator=gen, device=device)
            * 0.02
        ).to(torch.bfloat16)
        experts_per_rank = CHECKED_NUM_EXPERTS // _WORLD
        lo = rank * experts_per_rank
        self.mapping = torch.full(
            (CHECKED_NUM_EXPERTS,), -1, dtype=torch.int32, device=device
        )
        self.mapping[lo : lo + experts_per_rank] = torch.arange(
            experts_per_rank, dtype=torch.int32, device=device
        )

    def route(self, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = torch.nn.functional.linear(rows, self.gate).float()
        weights, ids = torch.topk(logits.softmax(dim=-1), CHECKED_TOP_K, dim=-1)
        return ids.to(torch.int32), weights

    def map_local(self, ids: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.moe import ep_touch_balance_local_ids, map_local_topk_ids

        if self.ring:
            return ep_touch_balance_local_ids(
                ids.contiguous(),
                ep_rank=self.rank,
                ep_size=_WORLD,
                num_local_primary=CHECKED_NUM_EXPERTS // _WORLD,
                scratch=self.scratch,
            )
        return map_local_topk_ids(ids, self.mapping)


def timing_calls(
    *,
    launcher,
    router: TimingRouter,
    gather: Callable[[torch.Tensor, torch.Tensor], None],
    x: torch.Tensor,
    out: torch.Tensor,
    real_rows_ptr: int,
    flat: bool,
    ring: bool,
) -> tuple[Callable[[], None], Callable[[], None]]:
    """The two timed paths of one bucket. dense: ``gather`` (b12x all-gather) of the m rows,
    the router over all 8m gathered rows and the local-id map; sparse: the router over the m
    own rows and ``launcher.launch`` (ring mode: then the touch balance on the received ids)."""

    def dense() -> None:
        gather(out, x)
        ids, _ = router.route(out)
        router.map_local(ids)

    def sparse() -> None:
        ids, weights = router.route(x)
        out_ids, _ = launcher.launch(
            out, x, ids, weights, real_rows_ptr, _CHECK_TIMEOUT_NS, flat=flat, ring=ring
        )
        if ring:
            router.map_local(out_ids)

    return dense, sparse


def synthetic_real_rows(*, m: int) -> list[int]:
    """Real rows of every rank's m synthetic rows; the rest are DP pad rows."""
    return [max(m - int(_PAD_ROW_FRACTION * m) - src % 3, 0) for src in range(_WORLD)]


def synthetic_real_rows_tensor(*, m: int, device: torch.device) -> torch.Tensor:
    """``synthetic_real_rows`` as the device int64[8] the kernels read."""
    return torch.tensor(synthetic_real_rows(m=m), dtype=torch.int64, device=device)


def synthetic_source(
    *, m: int, src: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Seeded rows [m, 5120] bf16, global expert ids [m, 6] int32 and weights [m, 6] fp32
    of rank ``src``; any rank (or a single test process) rebuilds the same tensors."""
    gen = torch.Generator(device=device).manual_seed(104729 * (src + 1) + m)
    mag = torch.pow(10.0, torch.rand((m, 1), generator=gen, device=device) * 3.0 - 2.0)
    x = (torch.randn((m, _ROW_ELEMS), generator=gen, device=device) * mag).to(
        torch.bfloat16
    )
    scores = torch.rand((m, CHECKED_NUM_EXPERTS), generator=gen, device=device)
    ids = scores.topk(CHECKED_TOP_K, dim=1).indices.to(torch.int32).contiguous()
    weights = torch.rand((m, CHECKED_TOP_K), generator=gen, device=device)
    return x, ids, weights


def synthetic_sources(
    *, m: int, device: torch.device
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    return [synthetic_source(m=m, src=src, device=device) for src in range(_WORLD)]


def ring_candidates(ids: torch.Tensor, rank: int) -> torch.Tensor:
    """Per expert id, whether ``rank`` holds it under the ring layout: as its home, or as the
    replica holder of a home's movable expert (ep_touch_balance.ring_physical_to_logical_map)."""
    experts_per_rank = CHECKED_NUM_EXPERTS // _WORLD
    home = ids // experts_per_rank
    index = ids - home * experts_per_rank
    replica = (home + index + 1) % _WORLD
    return (home == rank) | ((index < _WORLD - 1) & (replica == rank))


def expected_delivery(
    *,
    sources: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    real_rows: list[int],
    rank: int,
    ring: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """What ``rank`` must receive from every rank's (rows, global ids, weights): the gathered
    rows [8m, 5120], local ids, weights, and the mask of rows delivered to it. ``ring``: rows
    go to their ring candidates, and ids / weights are every real row's global ones."""
    experts_per_rank = CHECKED_NUM_EXPERTS // len(sources)
    lo = rank * experts_per_rank
    rows, ids_out, w_out, delivered = [], [], [], []
    for src, (x, ids, weights) in enumerate(sources):
        m = x.shape[0]
        is_real = torch.arange(m, device=x.device) < real_rows[src]
        local = (ids >= lo) & (ids < lo + experts_per_rank)
        held = ring_candidates(ids, rank) if ring else local
        got = is_real if src == rank else is_real & held.any(dim=1)
        # Own rows are copied, remote rows cross the links as e4m3 once.
        src_rows = x if src == rank else fp8_round_trip(x.float()).to(torch.bfloat16)
        rows.append(src_rows.masked_fill(~got.unsqueeze(1), 0.0))
        if ring:
            ids_out.append(
                torch.where(is_real.unsqueeze(1), ids, torch.full_like(ids, -1))
            )
            w_out.append(
                torch.where(is_real.unsqueeze(1), weights, torch.zeros_like(weights))
            )
        else:
            ids_out.append(
                torch.where(
                    local & got.unsqueeze(1), ids - lo, torch.full_like(ids, -1)
                )
            )
            w_out.append(
                torch.where(got.unsqueeze(1), weights, torch.zeros_like(weights))
            )
        delivered.append(got)
    return torch.cat(rows), torch.cat(ids_out), torch.cat(w_out), torch.cat(delivered)


def delivery_errors(
    *,
    sources: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    real_rows: list[int],
    rank: int,
    out: torch.Tensor,
    out_ids: torch.Tensor,
    out_w: torch.Tensor,
    ring: bool = False,
) -> list[str]:
    """What is wrong with one rank's receive: ids and weights must be bit-exact, rows not
    delivered exactly zero, and every delivered row finite and within _MAX_ROW_REL_L2 of
    the FP8 round trip of its source row (own rows: of the row itself)."""
    m = sources[0][0].shape[0]
    want, want_ids, want_w, delivered = expected_delivery(
        sources=sources, real_rows=real_rows, rank=rank, ring=ring
    )
    errors = []
    if not torch.equal(out_ids, want_ids):
        errors.append(f"m={m}: {(out_ids != want_ids).sum().item()} wrong ids")
    if not torch.equal(out_w, want_w):
        errors.append(f"m={m}: {(out_w != want_w).sum().item()} wrong weights")
    skipped = out[~delivered]
    nonzero = (skipped != 0).any(dim=1).sum().item()
    if nonzero:
        errors.append(f"m={m}: {nonzero} rows not delivered are not zero")
    got, ref = out[delivered].float(), want[delivered].float()
    if not torch.isfinite(got).all().item():
        errors.append(f"m={m}: a delivered row is not finite")
    elif got.numel():
        rel = (got - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-30)
        off = (rel > _MAX_ROW_REL_L2).sum().item()
        if off:
            errors.append(
                f"m={m}: {off} of {rel.numel()} delivered rows off the FP8 round trip"
                f" (worst rel-L2 {rel.max().item():.3g})"
            )
    return errors


def fp8_round_trip(x: torch.Tensor) -> torch.Tensor:
    """Per-row e4m3 quantize + dequantize as the push and receive kernels compute it
    (sgl_per_token_quant_fp8 arithmetic), fp32 in and out."""
    amax = x.abs().amax(dim=-1, keepdim=True)
    # A device divisor: CUDA torch multiplies by the rounded reciprocal of a Python-scalar
    # divisor, one ulp off the kernel's division in about half the rows, which moves
    # e4m3 rounding ties of bf16 inputs.
    scale = amax / torch.full_like(amax, _FP8_MAX)
    inv = torch.where(amax > 0, 1.0 / scale, torch.zeros_like(scale))
    q = (x * inv).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    return q.float() * scale


def _timing_rows(min_rows: int, max_rows: int) -> list[int]:
    rows = [m for m in _TIMING_ROWS if min_rows <= m <= max_rows]
    return rows if rows else [max_rows]


def _check_rows(min_rows: int, max_rows: int, admit_from: int) -> list[int]:
    """The row counts the startup self-check runs: the timed buckets and the debug floor."""
    rows = _timing_rows(min_rows, max_rows)
    if 0 < admit_from <= max_rows and admit_from not in rows:
        rows = sorted(rows + [admit_from])
    return rows


def _with_floor(admitted: list[bool], admit_from: int) -> list[bool]:
    """``admitted`` (per row count) with every count from ``admit_from`` up admitted; 0: unchanged."""
    if admit_from <= 0:
        return admitted
    return [m >= admit_from or ok for m, ok in enumerate(admitted)]


def _admitted_by_rows(
    bucket_admitted: dict[int, bool], min_rows: int, max_rows: int
) -> list[bool]:
    """Per row count (index 0 unused), its nearest measured bucket's choice; never below min_rows."""
    buckets = sorted(bucket_admitted)
    admitted = [False] * (max_rows + 1)
    for m in range(max(min_rows, 1), max_rows + 1):
        nearest = min(buckets, key=lambda b: abs(math.log(m / b)))
        admitted[m] = bucket_admitted[nearest]
    return admitted


def _format_status(
    times: dict[int, dict[str, float]],
    bucket_admitted: dict[int, bool],
    *,
    admit_from: int = 0,
    schedules: dict[int, str] | None = None,
) -> str:
    """e.g. "on [6:ring 1.52x 96:ring 1.71x 384:dense 1.04x]": per bucket, the path taken by
    timing (its schedule, or "sparse" without ``schedules``) and dense / sparse time, which the
    "not faster" outcome keeps too; "on (min_rows N) [...]" under the debug floor."""
    parts = []
    for m, sparse in sorted(bucket_admitted.items()):
        t = times[m]
        speedup = t["dense"] / t["sparse"] if t["sparse"] > 0 else math.inf
        name = (schedules or {}).get(m, "sparse") if sparse else "dense"
        parts.append(f"{m}:{name} {speedup:.2f}x")
    head = "on" if any(bucket_admitted.values()) else "off (not faster)"
    if admit_from > 0:
        head = f"on (min_rows {admit_from})"
    return f"{head} [{' '.join(parts)}]"
