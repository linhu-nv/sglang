"""Sparse-row FP8 push dispatch for the SM120 attention-DP x EP8 MoE input gather.

Replaces the b12x 2-island all-gather of the routed-MoE input where every rank routed its own
rows first: a row goes only to the ranks owning one of its experts (about 55% of them under
top-6 of 384 over 8 ranks), crosses the socket once, is quantized once, and DP pad rows are not
sent at all. Receivers get local expert ids with the rows, so they skip the router. Per row-count
bucket the startup timing keeps b12x unless the sparse path is faster. The kernels and the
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

import msgspec
import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

# The kernels' fixed shape (sparse_row_dispatch.cuh): 8 ranks, rows of 5120 bf16.
_WORLD = 8
_ROW_ELEMS = 5120
# Rows per rank the startup table measures; a call uses its nearest bucket in log space.
# Buckets below the handle's min_rows are not measured: 12-72 (graph bs 2-12 x 6 verify rows)
# only with SGLANG_OPT_SM120_MOE_SPARSE_DISPATCH_SMALL_ROWS.
_TIMING_ROWS = (12, 24, 48, 72, 96, 144, 192, 288, 384)
# Arbitrary margin so timing noise cannot flip a bucket onto the sparse path.
_MIN_SPEEDUP = 1.10
_TIMING_REPS = 20
_STRESS_CALLS = 200
# Serving waits: that long means a peer died or the protocol broke.
_WAIT_TIMEOUT_NS = 300 * 10**9
# Startup waits: every call there sits right behind an all-gather, so peers are close.
_CHECK_TIMEOUT_NS = 5 * 10**9
# DP MAX_LEN pad rows at the tail of every rank's rows at high load (~8%).
_PAD_ROW_FRACTION = 0.08
# The routing the startup check and timing model, and the only one admitted by default:
# DeepSeek-V4 target MoE layers (384 routed experts, top-6).
CHECKED_NUM_EXPERTS = 384
CHECKED_TOP_K = 6
# DSV4.1 DSpark draft MoE stages (dspark_n_routed_experts, dspark_num_experts_per_tok);
# checked and admitted only with SGLANG_OPT_SM120_MOE_SPARSE_DISPATCH_NEXTN.
DRAFT_NUM_EXPERTS = 128
DRAFT_TOP_K = 3
_FP8_MAX = 448.0
# One rounding tie resolved the other way costs a row ~1e-3 of rel-L2 at typical
# magnitudes; a stale, missing or misplaced row scores about 1.
_MAX_ROW_REL_L2 = 2e-3
# NVFP4 payload (sparse_row_dispatch.cuh): e2m1 blocks of 16 elements, e4m3 block scales,
# fp32 row scale; delivered as humming's MXFP8 operand (e4m3, e8m0 per 32 elements).
_FP4_BLOCK = 16
_FP4_MAX = 6.0
_FP4_MIN_AMAX = 1e-30
_MX_GROUP = 32
_MX_MIN_SCALE = 1e-30
# A flipped e2m1 tie moves a row by up to ~1e-2 of rel-L2; a broken payload scores > 0.1.
_MAX_ROW_REL_L2_FP4 = 2e-2
# The decode log line is comma-separated, so a startup failure is reported there on one
# line without commas, cut to this length.
_MAX_REASON_CHARS = 200

_status = ""
_payload_status = ""
_graph_dispatches = {"dense": 0, "sparse": 0}
# Dense captures by the first predicate that kept them off the sparse path (sparse_dispatch.py).
_graph_rejects: dict[str, int] = {}
# Sparse captures by payload: "nvfp4", or "fp8:<reason>" when the layer kept the FP8 payload.
_graph_payloads: dict[str, int] = {}


def get_sparse_dispatch_status() -> str:
    """One-line activation state for the decode log; empty when the path was never built."""
    if not any(_graph_dispatches.values()):
        return _status
    counts = " ".join(f"{k} {n}" for k, n in _graph_dispatches.items())
    status = f"{_status} graphs [{counts}]"
    if _graph_rejects:
        rejects = " ".join(f"{k} {n}" for k, n in sorted(_graph_rejects.items()))
        status += f" reject [{rejects}]"
    if _graph_payloads:
        payloads = " ".join(f"{k} {n}" for k, n in sorted(_graph_payloads.items()))
        status += f" payload [{payloads}]"
    return status


def set_sparse_dispatch_status(status: str) -> None:
    global _status
    _status = status


def get_payload_status() -> str:
    """``nvfp4 -> mxfp8 w13 input`` or ``fp8 (<reason>)``; empty when the path was never built."""
    return _payload_status


def set_payload_status(status: str) -> None:
    global _payload_status
    _payload_status = status


def note_graph_payload(payload: str) -> None:
    """Count a sparse MoE input gather captured into a CUDA graph under its payload."""
    if torch.cuda.is_current_stream_capturing():
        _graph_payloads[payload] = _graph_payloads.get(payload, 0) + 1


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


class ExpertGeometry(msgspec.Struct, frozen=True):
    """A MoE routing over the 8 ranks: expert e lives on rank e // experts_per_rank."""

    num_experts: int
    top_k: int

    @property
    def experts_per_rank(self) -> int:
        return self.num_experts // _WORLD


TARGET_GEOMETRY = ExpertGeometry(num_experts=CHECKED_NUM_EXPERTS, top_k=CHECKED_TOP_K)
DRAFT_GEOMETRY = ExpertGeometry(num_experts=DRAFT_NUM_EXPERTS, top_k=DRAFT_TOP_K)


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
        *,
        experts_per_rank: int | None = None,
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
            experts_per_rank or self.experts_per_rank,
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
        experts_per_rank: int | None = None,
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
            experts_per_rank or self.experts_per_rank,
            timeout_ns,
            self.err.data_ptr(),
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
        experts_per_rank: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.push(x, ids, weights, real_rows_ptr, experts_per_rank=experts_per_rank)
        self.proxy(ids.shape[0], timeout_ns)
        return self.receive(
            out,
            x,
            ids,
            weights,
            real_rows_ptr,
            timeout_ns,
            experts_per_rank=experts_per_rank,
        )

    def push_nvfp4(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        real_rows_ptr: int,
        *,
        experts_per_rank: int | None = None,
    ) -> None:
        from sglang.kernels.ops.communication.sparse_row_dispatch import (
            sparse_row_dispatch_push_nvfp4,
        )

        sparse_row_dispatch_push_nvfp4(
            x,
            ids,
            weights,
            real_rows_ptr,
            self.bases,
            self.rank,
            self.max_rows,
            experts_per_rank or self.experts_per_rank,
        )

    def proxy_nvfp4(self, m: int, timeout_ns: int) -> None:
        from sglang.kernels.ops.communication.sparse_row_dispatch import (
            sparse_row_dispatch_proxy_nvfp4,
        )

        sparse_row_dispatch_proxy_nvfp4(
            self.bases,
            self.local_base,
            m,
            self.rank,
            self.max_rows,
            timeout_ns,
            self.err.data_ptr(),
        )

    def receive_nvfp4(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        real_rows_ptr: int,
        timeout_ns: int,
        *,
        experts_per_rank: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(q [8m, 5120] e4m3, scale [8m, 40] int32, local ids, weights); see receive_nvfp4."""
        from sglang.kernels.ops.communication.sparse_row_dispatch import (
            SPARSE_ROW_DISPATCH_MX_SCALE_WORDS,
            sparse_row_dispatch_receive_nvfp4,
        )

        m, top_k = ids.shape
        rows = self.bases.numel() * m
        q = torch.empty((rows, _ROW_ELEMS), dtype=torch.float8_e4m3fn, device=x.device)
        scale = torch.empty(
            (rows, SPARSE_ROW_DISPATCH_MX_SCALE_WORDS), dtype=torch.int32, device=x.device
        )
        out_ids = torch.empty((rows, top_k), dtype=torch.int32, device=x.device)
        out_w = torch.empty((rows, top_k), dtype=torch.float32, device=x.device)
        sparse_row_dispatch_receive_nvfp4(
            q,
            scale,
            out_ids,
            out_w,
            x,
            ids,
            weights,
            real_rows_ptr,
            self.local_base,
            self.rank,
            self.max_rows,
            experts_per_rank or self.experts_per_rank,
            timeout_ns,
            self.err.data_ptr(),
        )
        return q, scale, out_ids, out_w

    def launch_nvfp4(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        real_rows_ptr: int,
        timeout_ns: int,
        *,
        experts_per_rank: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        self.push_nvfp4(
            x, ids, weights, real_rows_ptr, experts_per_rank=experts_per_rank
        )
        self.proxy_nvfp4(ids.shape[0], timeout_ns)
        return self.receive_nvfp4(
            x,
            ids,
            weights,
            real_rows_ptr,
            timeout_ns,
            experts_per_rank=experts_per_rank,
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
        fp4_payload: bool = False,
        small_rows: bool = False,
        draft: bool = False,
    ) -> None:
        """``admit_from`` > 0: every row count from it up takes the sparse path, whatever the
        timing says (SGLANG_OPT_SM120_MOE_SPARSE_DISPATCH_MIN_ROWS); it is self-checked too.
        ``fp4_payload``: also check and offer the NVFP4 payload delivered as humming's MXFP8
        w13 operand (SGLANG_OPT_SM120_MOE_SPARSE_DISPATCH_FP4); a failure keeps FP8 only.
        ``small_rows``: time, check and admit row counts below b12x's 2-island minimum too, and
        time the payload in use (SGLANG_OPT_SM120_MOE_SPARSE_DISPATCH_SMALL_ROWS).
        ``draft``: also check and admit the DSpark draft MoE routing (DRAFT_GEOMETRY)."""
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
        # Below this the b12x all-gather is one flat 8-rank TwoShot; only small_rows times it.
        self.min_rows = 1 if small_rows else reference.two_island_min_rows
        self.small_rows = small_rows
        # Routings a layer must match to be admitted; each is self-checked at startup.
        self.geometries = (
            (TARGET_GEOMETRY, DRAFT_GEOMETRY) if draft else (TARGET_GEOMETRY,)
        )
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
        times = self._max_over_ranks(local_times, log=not small_rows)
        # The synthetic rows must not stay reserved before KV-cache sizing.
        torch.cuda.empty_cache()
        self.fp4_payload = False
        payload = "fp8 (SGLANG_OPT_SM120_MOE_SPARSE_DISPATCH_FP4 off)"
        nvfp4_savings = None
        if fp4_payload:
            payload, nvfp4_savings = self._start_fp4_payload(reference)
        if small_rows:
            # Admit by the payload the sparse layers will carry.
            times = _with_sparse_times(times, nvfp4_savings)
            if self.rank == 0:
                _log_buckets(times, "nvfp4" if nvfp4_savings is not None else "fp8")
        bucket_admitted = {
            m: t["dense"] >= _MIN_SPEEDUP * t["sparse"] for m, t in times.items()
        }
        self._admitted = _with_floor(
            _admitted_by_rows(bucket_admitted, self.min_rows, self.max_rows_per_rank),
            self.admit_from,
        )
        status = _format_status(times, bucket_admitted, admit_from=self.admit_from)
        if fp4_payload:
            status += f" payload {payload.split(' ')[0]}"
        if DRAFT_GEOMETRY in self.geometries:
            status += f" draft {DRAFT_NUM_EXPERTS}e/top{DRAFT_TOP_K}"
        set_sparse_dispatch_status(status)
        set_payload_status(payload)
        if self.rank == 0:
            logger.info("[moe-sparse-dispatch] %s", status)
            logger.info("sparse dispatch payload: %s", payload)

    def admits(self, num_rows: int) -> bool:
        """Whether a dispatch of ``num_rows`` rows per rank takes the sparse path (rank-uniform)."""
        return 0 < num_rows <= self.max_rows_per_rank and self._admitted[num_rows]

    def dispatch_mxfp8(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        real_rows_ptr: int,
        *,
        experts_per_rank: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``dispatch`` with the NVFP4 payload: the delivered rows as humming's MXFP8 w13 operand,
        (q [8m, 5120] e4m3, scale [8m, 40] int32, local ids, weights); rows not delivered stay
        unwritten and have only -1 ids. Needs ``fp4_payload``."""
        return self._ranker.launch_nvfp4(
            x,
            ids,
            weights,
            real_rows_ptr,
            _WAIT_TIMEOUT_NS,
            experts_per_rank=experts_per_rank,
        )

    def _start_fp4_payload(self, reference) -> tuple[str, dict[int, float] | None]:
        """Self-check, stress and time the NVFP4 payload on every rank; the payload status and,
        when it is in use, how many microseconds per bucket its chain saves over FP8's
        (max over ranks of each)."""
        stages = (
            ("fp4_self_check", self._self_check_fp4),
            ("fp4_stress", self._stress_fp4),
            ("fp4_timing", self._time_fp4_buckets),
        )
        try:
            for stage, fn in stages:
                local_times = self._run_collectively(
                    stage, fn, reference, close_on_failure=False
                )
            self._run_collectively(
                "fp4_timing", self._check_error_word, close_on_failure=False
            )
        except StartupError as exc:
            # The FP8 payload passed its own checks and stays in use.
            if self.rank == 0:
                logger.warning("[moe-sparse-dispatch] NVFP4 payload DISABLED: %s", exc)
            return f"fp8 ({failure_status(exc).removeprefix('off ')})", None
        finally:
            torch.cuda.empty_cache()
        times = local_times.clone()
        dist.all_reduce(times, op=dist.ReduceOp.MAX, group=self._cpu_group)
        rows = _timing_rows(self.min_rows, self.max_rows_per_rank)
        if self.rank == 0:
            for i, m in enumerate(rows):
                logger.info(
                    "[moe-sparse-dispatch] m=%d sparse fp8 %.1f us nvfp4 %.1f us (%.2fx)",
                    m,
                    times[i, 0].item(),
                    times[i, 1].item(),
                    times[i, 0].item() / max(times[i, 1].item(), 1e-9),
                )
        self.fp4_payload = True
        savings = {m: times[i, 0].item() - times[i, 1].item() for i, m in enumerate(rows)}
        return "nvfp4 -> mxfp8 w13 input", savings

    def _self_check_fp4(self, reference) -> None:
        errors = []
        for geometry, m in self._check_cases():
            sources = synthetic_sources(m=m, device=self.device, geometry=geometry)
            x, ids, weights = sources[self.rank]
            real_rows = synthetic_real_rows_tensor(m=m, device=self.device)
            self._separate(reference)
            q, scale, out_ids, out_w = self._ranker.launch_nvfp4(
                x,
                ids,
                weights,
                real_rows.data_ptr(),
                _CHECK_TIMEOUT_NS,
                experts_per_rank=geometry.experts_per_rank,
            )
            torch.cuda.synchronize(self.device)
            errors += delivery_errors_mxfp8(
                sources=sources,
                real_rows=synthetic_real_rows(m=m),
                rank=self.rank,
                q=q,
                scale=scale,
                out_ids=out_ids,
                out_w=out_w,
                geometry=geometry,
            )
        err = self._ranker.error_word()
        if err:
            errors.append(f"a wait timed out (error word {err:#x})")
        if errors:
            raise RuntimeError("; ".join(errors))

    def _stress_fp4(self, reference) -> None:
        """Back-to-back NVFP4 calls, alternating with FP8 calls on the same region (and over the
        stress cases' row counts and routings), must repeat bit for bit on every delivered row."""
        cases = [
            _StressCase(geometry=geometry, m=m, rank=self.rank, device=self.device)
            for geometry, m in self._stress_cases()
        ]
        firsts = []
        for case in cases:
            self._separate(reference)
            q, scale, out_ids, out_w = case.launch_nvfp4(self._ranker)
            firsts.append((q, scale, out_ids, out_w, (out_ids >= 0).any(dim=1)))
        mismatches = torch.zeros((), dtype=torch.int64, device=self.device)
        for i in range(_STRESS_CALLS // 4):
            case = cases[(i // 2) % len(cases)]
            self._separate(reference)
            if i % 2:
                case.launch(self._ranker)
                continue
            first_q, first_scale, first_ids, first_w, delivered = firsts[
                (i // 2) % len(cases)
            ]
            q, scale, out_ids, out_w = case.launch_nvfp4(self._ranker)
            mismatches += (q.view(torch.uint8) != first_q.view(torch.uint8))[
                delivered
            ].sum()
            mismatches += (scale != first_scale)[delivered].sum()
            mismatches += (out_ids != first_ids).sum() + (out_w != first_w).sum()
        bad = mismatches.item()
        err = self._ranker.error_word()
        if bad or err:
            raise RuntimeError(
                f"{bad} elements changed across repeated NVFP4 calls (error word {err:#x})"
            )

    def _time_fp4_buckets(self, reference) -> torch.Tensor:
        """Per bucket, this rank's mean microseconds of the FP8 and the NVFP4 sparse chains."""
        rows = _timing_rows(self.min_rows, self.max_rows_per_rank)
        times = torch.zeros((len(rows), 2), dtype=torch.float64)
        for i, m in enumerate(rows):
            x, ids, weights = synthetic_source(m=m, src=self.rank, device=self.device)
            real_rows = synthetic_real_rows_tensor(m=m, device=self.device)
            out = torch.empty(
                (_WORLD * m, _ROW_ELEMS), dtype=torch.bfloat16, device=self.device
            )
            ptr = real_rows.data_ptr()
            times[i, 0] = self._time_path(
                reference,
                lambda: self._ranker.launch(
                    out, x, ids, weights, ptr, _CHECK_TIMEOUT_NS
                ),
            )
            times[i, 1] = self._time_path(
                reference,
                lambda: self._ranker.launch_nvfp4(
                    x, ids, weights, ptr, _CHECK_TIMEOUT_NS
                ),
            )
        return times

    def dispatch(
        self,
        out: torch.Tensor,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        real_rows_ptr: int,
        *,
        experts_per_rank: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather into ``out`` [8m, 5120] the rows this rank owns an expert of; return their
        local ids [8m, top_k] int32 (-1 where not delivered) and weights [8m, top_k] fp32."""
        return self._ranker.launch(
            out,
            x,
            ids,
            weights,
            real_rows_ptr,
            _WAIT_TIMEOUT_NS,
            experts_per_rank=experts_per_rank,
        )

    def admits_geometry(
        self, *, num_experts: int, experts_per_rank: int, top_k: int
    ) -> bool:
        """Whether a layer with this routing was self-checked and may take the sparse path."""
        geometry = ExpertGeometry(num_experts=num_experts, top_k=top_k)
        return (
            geometry in self.geometries
            and experts_per_rank == geometry.experts_per_rank
        )

    def _check_cases(self) -> list[tuple[ExpertGeometry, int]]:
        """(routing, rows per rank) of every startup self-check call."""
        rows = _check_rows(self.min_rows, self.max_rows_per_rank, self.admit_from)
        return [(geometry, m) for geometry in self.geometries for m in rows]

    def _run_collectively(
        self, stage: str, fn: Callable, *args, close_on_failure: bool = True
    ):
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
            if close_on_failure:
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
        for geometry, m in self._check_cases():
            sources = synthetic_sources(m=m, device=self.device, geometry=geometry)
            x, ids, weights = sources[self.rank]
            real_rows = synthetic_real_rows_tensor(m=m, device=self.device)
            out = torch.full(
                (_WORLD * m, _ROW_ELEMS),
                float("nan"),
                dtype=torch.bfloat16,
                device=self.device,
            )
            self._separate(reference)
            out_ids, out_w = self._ranker.launch(
                out,
                x,
                ids,
                weights,
                real_rows.data_ptr(),
                _CHECK_TIMEOUT_NS,
                experts_per_rank=geometry.experts_per_rank,
            )
            torch.cuda.synchronize(self.device)
            errors += delivery_errors(
                sources=sources,
                real_rows=synthetic_real_rows(m=m),
                rank=self.rank,
                out=out,
                out_ids=out_ids,
                out_w=out_w,
                geometry=geometry,
            )
        err = self._ranker.error_word()
        if err:
            errors.append(f"a wait timed out (error word {err:#x})")
        if errors:
            raise RuntimeError("; ".join(errors))

    def _stress(self, reference) -> None:
        """Back-to-back calls with only the separating all-gather between them, cycling over the
        stress cases on one region, must repeat bit for bit."""
        cases = [
            _StressCase(geometry=geometry, m=m, rank=self.rank, device=self.device)
            for geometry, m in self._stress_cases()
        ]
        firsts = []
        for case in cases:
            self._separate(reference)
            out_ids, out_w = case.launch(self._ranker)
            firsts.append((case.out.clone(), out_ids, out_w))
        mismatches = torch.zeros((), dtype=torch.int64, device=self.device)
        for i in range(_STRESS_CALLS):
            case = cases[i % len(cases)]
            first, first_ids, first_w = firsts[i % len(cases)]
            self._separate(reference)
            out_ids, out_w = case.launch(self._ranker)
            mismatches += (case.out != first).sum() + (out_ids != first_ids).sum()
            mismatches += (out_w != first_w).sum()
        bad = mismatches.item()
        err = self._ranker.error_word()
        if bad or err:
            raise RuntimeError(
                f"{bad} elements changed across {_STRESS_CALLS} repeated calls"
                f" (error word {err:#x})"
            )

    def _stress_cases(self) -> list[tuple[ExpertGeometry, int]]:
        """(routing, rows per rank) the stress cycles over on one region: m=144 target rows,
        plus the smallest timed bucket with small_rows and the draft routing when checked."""
        smallest = _timing_rows(self.min_rows, self.max_rows_per_rank)[0]
        cases = [(TARGET_GEOMETRY, min(144, self.max_rows_per_rank))]
        if self.small_rows:
            cases.append((TARGET_GEOMETRY, smallest))
        if DRAFT_GEOMETRY in self.geometries:
            cases.append((DRAFT_GEOMETRY, smallest))
        return cases

    def _time_buckets(self, reference) -> torch.Tensor:
        """Per bucket, this rank's mean microseconds of the dense and the sparse path."""
        rows = _timing_rows(self.min_rows, self.max_rows_per_rank)
        times = torch.zeros((len(rows), 2), dtype=torch.float64)
        router = TimingRouter(rank=self.rank, device=self.device)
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
            )
            times[i, 0] = self._time_path(reference, dense)
            times[i, 1] = self._time_path(reference, sparse)
        return times

    def _max_over_ranks(
        self, local_times: torch.Tensor, *, log: bool
    ) -> dict[int, dict[str, float]]:
        times = local_times.clone()
        dist.all_reduce(times, op=dist.ReduceOp.MAX, group=self._cpu_group)
        rows = _timing_rows(self.min_rows, self.max_rows_per_rank)
        table = {
            m: {"dense": times[i, 0].item(), "sparse": times[i, 1].item()}
            for i, m in enumerate(rows)
        }
        if log and self.rank == 0:
            _log_buckets(table, "fp8")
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


class _StressCase:
    """One rank's synthetic call of a stress case and its FP8 output buffer."""

    def __init__(
        self, *, geometry: ExpertGeometry, m: int, rank: int, device: torch.device
    ) -> None:
        self.geometry = geometry
        self.x, self.ids, self.weights = synthetic_source(
            m=m, src=rank, device=device, geometry=geometry
        )
        self.real_rows = synthetic_real_rows_tensor(m=m, device=device)
        self.out = torch.zeros(
            (_WORLD * m, _ROW_ELEMS), dtype=torch.bfloat16, device=device
        )

    def launch(self, ranker: SparseRowDispatchRank):
        return ranker.launch(
            self.out,
            self.x,
            self.ids,
            self.weights,
            self.real_rows.data_ptr(),
            _CHECK_TIMEOUT_NS,
            experts_per_rank=self.geometry.experts_per_rank,
        )

    def launch_nvfp4(self, ranker: SparseRowDispatchRank):
        return ranker.launch_nvfp4(
            self.x,
            self.ids,
            self.weights,
            self.real_rows.data_ptr(),
            _CHECK_TIMEOUT_NS,
            experts_per_rank=self.geometry.experts_per_rank,
        )


def _with_sparse_times(
    times: dict[int, dict[str, float]], nvfp4_savings: dict[int, float] | None
) -> dict[int, dict[str, float]]:
    """``times`` with the sparse column of the payload in use. The NVFP4 timing runs the
    chain alone, so its saving over the FP8 chain comes off the FP8 path (router included)."""
    if nvfp4_savings is None:
        return times
    return {
        m: {"dense": t["dense"], "sparse": t["sparse"] - nvfp4_savings[m]}
        for m, t in times.items()
    }


def _log_buckets(times: dict[int, dict[str, float]], payload: str) -> None:
    for m, t in times.items():
        logger.info(
            "[moe-sparse-dispatch] m=%d sparse %s %.1f us dense %.1f us -> %s",
            m,
            payload,
            t["sparse"],
            t["dense"],
            "sparse" if t["dense"] >= _MIN_SPEEDUP * t["sparse"] else "dense",
        )


class TimingRouter:
    """The startup timing's model of a target MoE router: bf16 gate GEMM over the 384
    experts, softmax top-6, and the global-to-local id map the dense path runs after it."""

    def __init__(self, *, rank: int, device: torch.device) -> None:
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
        from sglang.kernels.ops.moe import map_local_topk_ids

        return map_local_topk_ids(ids, self.mapping)


def timing_calls(
    *,
    launcher,
    router: TimingRouter,
    gather: Callable[[torch.Tensor, torch.Tensor], None],
    x: torch.Tensor,
    out: torch.Tensor,
    real_rows_ptr: int,
) -> tuple[Callable[[], None], Callable[[], None]]:
    """The two timed paths of one bucket. dense: ``gather`` (b12x all-gather) of the m rows,
    the router over all 8m gathered rows and the local-id map; sparse: the router over the m
    own rows and ``launcher.launch`` (push, proxy, receive)."""

    def dense() -> None:
        gather(out, x)
        ids, _ = router.route(out)
        router.map_local(ids)

    def sparse() -> None:
        ids, weights = router.route(x)
        launcher.launch(out, x, ids, weights, real_rows_ptr, _CHECK_TIMEOUT_NS)

    return dense, sparse


def synthetic_real_rows(*, m: int) -> list[int]:
    """Real rows of every rank's m synthetic rows; the rest are DP pad rows."""
    return [max(m - int(_PAD_ROW_FRACTION * m) - src % 3, 0) for src in range(_WORLD)]


def synthetic_real_rows_tensor(*, m: int, device: torch.device) -> torch.Tensor:
    """``synthetic_real_rows`` as the device int64[8] the kernels read."""
    return torch.tensor(synthetic_real_rows(m=m), dtype=torch.int64, device=device)


def synthetic_source(
    *,
    m: int,
    src: int,
    device: torch.device,
    geometry: ExpertGeometry = TARGET_GEOMETRY,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Seeded rows [m, 5120] bf16, global expert ids [m, top_k] int32 and weights [m, top_k]
    fp32 of rank ``src``; any rank (or a single test process) rebuilds the same tensors."""
    gen = torch.Generator(device=device).manual_seed(104729 * (src + 1) + m)
    mag = torch.pow(10.0, torch.rand((m, 1), generator=gen, device=device) * 3.0 - 2.0)
    x = (torch.randn((m, _ROW_ELEMS), generator=gen, device=device) * mag).to(
        torch.bfloat16
    )
    scores = torch.rand((m, geometry.num_experts), generator=gen, device=device)
    ids = scores.topk(geometry.top_k, dim=1).indices.to(torch.int32).contiguous()
    weights = torch.rand((m, geometry.top_k), generator=gen, device=device)
    return x, ids, weights


def synthetic_sources(
    *, m: int, device: torch.device, geometry: ExpertGeometry = TARGET_GEOMETRY
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    return [
        synthetic_source(m=m, src=src, device=device, geometry=geometry)
        for src in range(_WORLD)
    ]


def expected_delivery(
    *,
    sources: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    real_rows: list[int],
    rank: int,
    geometry: ExpertGeometry = TARGET_GEOMETRY,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """What ``rank`` must receive from every rank's (rows, global ids, weights): the gathered
    rows [8m, 5120], local ids, weights, and the mask of rows delivered to it."""
    experts_per_rank = geometry.experts_per_rank
    lo = rank * experts_per_rank
    rows, ids_out, w_out, delivered = [], [], [], []
    for src, (x, ids, weights) in enumerate(sources):
        m = x.shape[0]
        is_real = torch.arange(m, device=x.device) < real_rows[src]
        local = (ids >= lo) & (ids < lo + experts_per_rank)
        got = is_real if src == rank else is_real & local.any(dim=1)
        # Own rows are copied, remote rows cross the links as e4m3 once.
        src_rows = x if src == rank else fp8_round_trip(x.float()).to(torch.bfloat16)
        rows.append(src_rows.masked_fill(~got.unsqueeze(1), 0.0))
        ids_out.append(
            torch.where(local & got.unsqueeze(1), ids - lo, torch.full_like(ids, -1))
        )
        w_out.append(torch.where(got.unsqueeze(1), weights, torch.zeros_like(weights)))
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
    geometry: ExpertGeometry = TARGET_GEOMETRY,
) -> list[str]:
    """What is wrong with one rank's receive: ids and weights must be bit-exact, rows not
    delivered exactly zero, and every delivered row finite and within _MAX_ROW_REL_L2 of
    the FP8 round trip of its source row (own rows: of the row itself)."""
    m = sources[0][0].shape[0]
    want, want_ids, want_w, delivered = expected_delivery(
        sources=sources, real_rows=real_rows, rank=rank, geometry=geometry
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


def _device_div(num: torch.Tensor, den: float) -> torch.Tensor:
    # A device divisor, for the reason given in fp8_round_trip.
    return num / torch.full_like(num, den)


def _e4m3_round_up(target: torch.Tensor) -> torch.Tensor:
    """uint8 e4m3 of the smallest e4m3 value >= ``target`` (>= 0), capped at 448 (e4m3_round_up)."""
    rounded = target.to(torch.float8_e4m3fn)
    byte = rounded.view(torch.uint8).to(torch.int32)
    up = (rounded.float() < target) & (byte < 0x7E)
    return (byte + up.to(torch.int32)).to(torch.uint8)


def _e2m1_codes(x: torch.Tensor) -> torch.Tensor:
    """e2m1 codes, round to nearest even, saturating at 6, as the push kernel's e2m1_code."""
    a = x.abs()
    mag = sum(
        cmp.to(torch.int32)
        for cmp in (a > 0.25, a >= 0.75, a > 1.25, a >= 1.75, a > 2.5, a >= 3.5, a > 5.0)
    )
    return mag + 8 * (x < 0).to(torch.int32)


def _e2m1_values(codes: torch.Tensor) -> torch.Tensor:
    mags = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    table = torch.tensor(
        mags + [-v for v in mags], dtype=torch.float32, device=codes.device
    )
    return table[codes.long()]


def nvfp4_round_trip(x: torch.Tensor) -> torch.Tensor:
    """fp32 [n, 5120]: rows encoded as the NVFP4 push encodes them and decoded as the receive
    decodes them (e2m1 per element, e4m3 per 16 rounded up, fp32 row scale amax / 2688)."""
    x = x.float()
    blocks = x.view(x.shape[0], -1, _FP4_BLOCK)
    block_amax = blocks.abs().amax(dim=-1)
    amax = block_amax.amax(dim=-1, keepdim=True)
    row_scale = _device_div(amax, _FP4_MAX * _FP8_MAX)
    scale_byte = _e4m3_round_up(block_amax / (row_scale * _FP4_MAX))
    block_scale = scale_byte.view(torch.float8_e4m3fn).float() * row_scale
    inv = torch.where(
        block_scale > 0,
        torch.ones_like(block_scale) / block_scale,
        torch.zeros_like(block_scale),
    )
    codes = _e2m1_codes(blocks * inv.unsqueeze(-1))
    values = _e2m1_values(codes) * block_scale.unsqueeze(-1)
    zero_row = ~(amax >= _FP4_MIN_AMAX)
    return values.view_as(x).masked_fill(zero_row, 0.0)


def mxfp8_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """humming's dynamic-group e4m3 / e8m0 input quantization of fp32 rows [n, 5120]:
    (values [n, 5120] uint8 e4m3, scales [n, 160] uint8 e8m0, one per 32 elements)."""
    groups = x.float().view(x.shape[0], -1, _MX_GROUP)
    raw = _device_div(groups.abs().amax(dim=-1), _FP8_MAX).clamp_min(_MX_MIN_SCALE)
    bits = (raw.view(torch.int32) + 0x007FFFFF) & 0x7F800000
    multiplier = torch.ones_like(raw) / bits.view(torch.float32)
    q = (groups * multiplier.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return q.view(torch.uint8).view_as(x), (bits >> 23).to(torch.uint8)


def mxfp8_dequantize(q: torch.Tensor, scale_bytes: torch.Tensor) -> torch.Tensor:
    """fp32 [n, 5120] of e4m3 ``q`` (any 8-bit dtype) and e8m0 ``scale_bytes`` [n, 160]."""
    values = q.contiguous().view(torch.float8_e4m3fn).float()
    scale = torch.pow(2.0, scale_bytes.to(torch.float32) - 127.0)
    groups = values.view(values.shape[0], -1, _MX_GROUP) * scale.unsqueeze(-1)
    return groups.view_as(values)


def expected_delivery_mxfp8(
    *,
    sources: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    real_rows: list[int],
    rank: int,
    geometry: ExpertGeometry = TARGET_GEOMETRY,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``expected_delivery`` for the NVFP4 payload: (values [8m, 5120] uint8 e4m3, scales
    [8m, 160] uint8 e8m0, local ids, weights, delivered mask); rows not delivered are zero here."""
    rows, want_ids, want_w, delivered = expected_delivery(
        sources=sources, real_rows=real_rows, rank=rank, geometry=geometry
    )
    m = sources[0][0].shape[0]
    values = torch.cat(
        [
            x.float() if src == rank else nvfp4_round_trip(x)
            for src, (x, _, _) in enumerate(sources)
        ]
    )
    q, scale = mxfp8_quantize(values.masked_fill(~delivered.unsqueeze(1), 0.0))
    assert rows.shape[0] == _WORLD * m
    return q, scale, want_ids, want_w, delivered


def delivery_errors_mxfp8(
    *,
    sources: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    real_rows: list[int],
    rank: int,
    q: torch.Tensor,
    scale: torch.Tensor,
    out_ids: torch.Tensor,
    out_w: torch.Tensor,
    geometry: ExpertGeometry = TARGET_GEOMETRY,
) -> list[str]:
    """What is wrong with one rank's NVFP4 receive: ids and weights must be bit-exact and every
    delivered row's MXFP8 operand finite and within _MAX_ROW_REL_L2_FP4 of the reference chain."""
    m = sources[0][0].shape[0]
    want_q, want_scale, want_ids, want_w, delivered = expected_delivery_mxfp8(
        sources=sources, real_rows=real_rows, rank=rank, geometry=geometry
    )
    errors = []
    if not torch.equal(out_ids, want_ids):
        errors.append(f"m={m}: {(out_ids != want_ids).sum().item()} wrong ids")
    if not torch.equal(out_w, want_w):
        errors.append(f"m={m}: {(out_w != want_w).sum().item()} wrong weights")
    if not delivered.any().item():
        return errors
    scale_bytes = scale.contiguous().view(torch.uint8).view(scale.shape[0], -1)
    got = mxfp8_dequantize(q[delivered], scale_bytes[delivered])
    ref = mxfp8_dequantize(want_q[delivered], want_scale[delivered])
    if not torch.isfinite(got).all().item():
        errors.append(f"m={m}: a delivered row is not finite")
        return errors
    rel = (got - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-30)
    off = (rel > _MAX_ROW_REL_L2_FP4).sum().item()
    if off:
        errors.append(
            f"m={m}: {off} of {rel.numel()} delivered rows off the NVFP4 -> MXFP8 reference"
            f" (worst rel-L2 {rel.max().item():.3g})"
        )
    return errors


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
) -> str:
    """e.g. "on [96:sparse 1.52x 144:sparse 1.71x 384:dense 1.04x]": per bucket, the path
    taken by timing and dense / sparse time, which the "not faster" outcome keeps too;
    "on (min_rows N) [...]" under the debug floor."""
    parts = []
    for m, sparse in sorted(bucket_admitted.items()):
        t = times[m]
        speedup = t["dense"] / t["sparse"] if t["sparse"] > 0 else math.inf
        parts.append(f"{m}:{'sparse' if sparse else 'dense'} {speedup:.2f}x")
    head = "on" if any(bucket_admitted.values()) else "off (not faster)"
    if admit_from > 0:
        head = f"on (min_rows {admit_from})"
    return f"{head} [{' '.join(parts)}]"
