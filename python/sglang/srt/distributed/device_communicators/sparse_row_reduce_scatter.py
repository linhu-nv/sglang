"""Sparse-row FP8 push reduce-scatter for the SM120 attention-DP x EP8 MoE combine.

Replaces the b12x two-shot reduce-scatter for the routed-expert partial only, where
~45% of the rows are exact zeros (tokens with no expert on the sending rank) and DP pad
rows are zero too. Two sparse schedules share one cudaIpc region: flat (every row pushed
to its home) and island (the b12x 2x4 tree with zero rows dropped at every stage). Per
row-count bucket the startup timing picks the fastest of b12x / flat / island. The
kernels and the receive-region protocol live in
``sglang/kernels/jit/csrc/distributed/sparse_row_rs.cuh``. Callers must separate two
calls with a collective every rank enters (the MoE dispatch all-gather); see the
protocol note there.
"""

from __future__ import annotations

import ctypes
import logging
import math
from enum import IntEnum

import torch
import torch.distributed as dist

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Rows per rank the startup table measures; a call uses its nearest bucket in log space.
_TIMING_ROWS = (16, 48, 96, 144, 192, 288, 384)
# Arbitrary margin so timing noise cannot flip a bucket onto a sparse path.
_MIN_SPEEDUP = 1.10
_TIMING_REPS = 20
_STRESS_CALLS = 200
# Serving waits: that long means a peer died or the protocol broke. A shorter wait would
# return before a merely slow peer pushes and desynchronize every later combine.
_WAIT_TIMEOUT_NS = 300 * 10**9
# Startup waits: every call there sits right behind an all-gather, so peers are close.
_CHECK_TIMEOUT_NS = 5 * 10**9
# Fraction of all-zero rows in the synthetic partials (EP8 top-6 of 384: 0.446).
_ZERO_ROW_FRACTION = 0.45
# Tail of every rank's rows that is zero on all sources (DP MAX_LEN pad rows at high load).
_PAD_ROW_FRACTION = 0.13
# Island payloads narrower than fp8 (sparse_row_rs.cuh). Rel-L2 of the combined synthetic
# partials against their exact sum on 8 x RTX 6000D (bench_sparse_row_combine_packed.py):
# fp8 0.029-0.031, nvfp4 0.113-0.125, mxfp6 0.031-0.034.
# Bound on that rel-L2; a broken layout or a lost row scores far above it.
_PACKED_REL_L2_BOUND = {"nvfp4": 0.16, "mxfp6": 0.06}
# Bound on the rel-L2 against the torch model of the same payload; a tie rounded the other
# way after an FMA moves an element by one code step, a misplaced block scores > 0.1.
_PACKED_MODEL_REL_L2_BOUND = 0.02


class Schedule(IntEnum):
    B12X = 0
    FLAT = 1
    ISLAND = 2


_status = ""
_payload_status = ""
# Combines captured into CUDA graphs, per schedule that ran (B12X includes declined shapes).
_graph_combines = {schedule: 0 for schedule in Schedule}


def get_sparse_combine_status() -> str:
    """One-line activation state for the decode log; empty when the path was never built."""
    payload = f" payload {_payload_status}" if _payload_status else ""
    if not any(_graph_combines.values()):
        return f"{_status}{payload}"
    counts = " ".join(f"{s.name.lower()} {n}" for s, n in _graph_combines.items())
    return f"{_status}{payload} graphs [{counts}]"


def set_sparse_combine_status(status: str) -> None:
    global _status
    _status = status


def _set_payload_status(status: str) -> None:
    global _payload_status
    _payload_status = status


def _note_graph_combine(schedule: Schedule) -> None:
    if torch.cuda.is_current_stream_capturing():
        _graph_combines[schedule] += 1


class SparseRowReduceScatter:
    """8-rank sparse-row reduce-scatter over cudaIpc regions, choosing b12x / flat / island per row count."""

    def __init__(
        self,
        cpu_group,
        device: torch.device,
        world_size: int,
        *,
        max_rows_per_rank: int,
        reference,
        use_island: bool,
    ) -> None:
        from sglang.kernels.ops.communication.sparse_row_rs import (
            SPARSE_ROW_RS_ROW_ELEMS,
            SPARSE_ROW_RS_WORLD,
        )

        if world_size != SPARSE_ROW_RS_WORLD:
            raise ValueError(f"sparse-row reduce-scatter needs 8 ranks, got {world_size}")
        self.world_size = world_size
        self.row_elems = SPARSE_ROW_RS_ROW_ELEMS
        self.max_rows_per_rank = max_rows_per_rank
        self.rank = dist.get_rank(group=cpu_group)
        self.device = device
        self._cpu_group = cpu_group
        self._pointers: list[int] | None = None
        self._local_base = 0
        self._pair_base = 0
        self._bases: torch.Tensor | None = None
        # u32 error word the waits OR a bit into on timeout (int32 holds the same bits).
        self._err = torch.zeros((1,), dtype=torch.int32, device=device)
        self._schedules: list[Schedule] = [Schedule.B12X] * (max_rows_per_rank + 1)
        # Wire format of the island kernels; the flat schedule always ships fp8.
        self._payload = "fp8"
        set_sparse_combine_status("off (initializing)")

        self._run_collectively(self._load_kernels)
        self._map_regions()
        # The island schedule has b12x 2-island's two quantization points, so it only replaces
        # b12x where b12x itself runs 2-island; below that b12x quantizes once.
        island_min_rows = (
            reference.two_island_min_rows
            if use_island and reference.ts4 is not None
            else max_rows_per_rank + 1
        )
        self._run_collectively(self._self_check, reference, Schedule.FLAT)
        island_ok = island_min_rows <= max_rows_per_rank and self._try_island_check(
            reference
        )
        self._payload = self._choose_payload(reference, island_ok)
        if self._payload != "fp8":
            # A packed island payload is lossy at every row count, so the island may also take
            # the small row counts b12x gathers flat, wherever its timing wins.
            island_min_rows = 1
        times = self._measure(reference, island_ok)
        self._run_collectively(self._check_err_word, "timing")
        # The synthetic partials must not stay reserved before KV-cache sizing.
        torch.cuda.empty_cache()
        no_island = {
            m: _fastest(t[: Schedule.ISLAND] + [math.inf]) for m, t in times.items()
        }
        bucket_schedules = {
            m: _fastest(t) if m >= island_min_rows else no_island[m]
            for m, t in times.items()
        }
        self._schedules = _schedules_by_rows(
            bucket_schedules, no_island, island_min_rows, max_rows_per_rank
        )
        status = _format_status(times, bucket_schedules)
        set_sparse_combine_status(status)
        if self.rank == 0:
            logger.info("[moe-sparse-combine] %s", status)

    def _run_collectively(self, fn, *args) -> None:
        """Run a local step; if any rank raised, every rank raises (no rank is left in a collective)."""
        local_err = None
        try:
            fn(*args)
        except Exception as exc:  # noqa: BLE001 - re-raised below on every rank
            local_err = f"{type(exc).__name__}: {exc}"
        errors: list[str | None] = [None] * self.world_size
        dist.all_gather_object(errors, local_err, group=self._cpu_group)
        failed = [f"rank {r}: {e}" for r, e in enumerate(errors) if e is not None]
        if failed:
            self.close()
            raise RuntimeError("; ".join(failed))

    def _try_island_check(self, reference) -> bool:
        """Self-check the island schedule; on failure anywhere, every rank drops only the island schedule."""
        local_err = None
        try:
            self._self_check(reference, Schedule.ISLAND)
        except Exception as exc:  # noqa: BLE001 - reported below, flat and b12x stay usable
            local_err = f"{type(exc).__name__}: {exc}"
        errors: list[str | None] = [None] * self.world_size
        dist.all_gather_object(errors, local_err, group=self._cpu_group)
        failed = [f"rank {r}: {e}" for r, e in enumerate(errors) if e is not None]
        if not failed:
            return True
        if self.rank == 0:
            logger.warning(
                "[moe-sparse-combine] island schedule DISABLED: %s", "; ".join(failed)
            )
        self._reset_region()
        return False

    def _choose_payload(self, reference, island_ok: bool) -> str:
        """The island payload all ranks use: the requested one if its self-check passed on every rank, else fp8."""
        from sglang.kernels.ops.communication.sparse_row_rs import (
            SPARSE_ROW_RS_PAYLOADS,
        )

        wanted = envs.SGLANG_OPT_SM120_MOE_SPARSE_COMBINE_PAYLOAD.get()
        if wanted == "fp8":
            return "fp8"
        if wanted not in SPARSE_ROW_RS_PAYLOADS:
            return self._payload_fallback(f"unknown payload {wanted!r}")
        if not island_ok:
            return self._payload_fallback("island schedule off")
        local_err = None
        try:
            self._self_check(reference, Schedule.ISLAND, wanted)
        except Exception as exc:  # noqa: BLE001 - reported below, the fp8 payload stays usable
            local_err = f"{type(exc).__name__}: {exc}"
        errors: list[str | None] = [None] * self.world_size
        dist.all_gather_object(errors, local_err, group=self._cpu_group)
        failed = [f"rank {r}: {e}" for r, e in enumerate(errors) if e is not None]
        if failed:
            self._reset_region()
            return self._payload_fallback("; ".join(failed))
        _set_payload_status(wanted)
        if self.rank == 0:
            logger.info("[moe-sparse-combine] sparse combine payload: %s", wanted)
        return wanted

    def _payload_fallback(self, reason: str) -> str:
        # The status goes into the comma-separated decode line.
        reason = reason.replace(",", ";")[:200]
        _set_payload_status(f"fp8 ({reason})")
        if self.rank == 0:
            logger.warning(
                "[moe-sparse-combine] sparse combine payload: fp8 (%s)", reason
            )
        return "fp8"

    def _reset_region(self) -> None:
        """Clear every tag and the error word once no rank has a sparse kernel in flight."""
        from sglang.kernels.ops.communication.sparse_row_rs import (
            sparse_row_rs_region_bytes,
        )
        from sglang.srt.distributed.device_communicators.cuda_wrapper import (
            CudaRTLibrary,
        )

        torch.cuda.synchronize(self.device)
        dist.barrier(group=self._cpu_group)
        lib = CudaRTLibrary()
        lib.cudaMemset(
            ctypes.c_void_p(self._local_base),
            0,
            sparse_row_rs_region_bytes(self.max_rows_per_rank),
        )
        lib.cudaDeviceSynchronize()
        self._err.zero_()
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self._cpu_group)

    def _check_err_word(self, phase: str) -> None:
        torch.cuda.synchronize(self.device)
        err = int(self._err.item())
        if err:
            raise RuntimeError(f"a wait timed out during {phase} (error word {err:#x})")

    def _load_kernels(self) -> None:
        from sglang.kernels.ops.communication.sparse_row_rs import load_sparse_row_rs

        load_sparse_row_rs()

    def _map_regions(self) -> None:
        from sglang.kernels.ops.communication.sparse_row_rs import (
            sparse_row_rs_region_bytes,
        )
        from sglang.srt.distributed.device_communicators.cuda_wrapper import (
            CudaRTLibrary,
        )
        from sglang.srt.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )

        nbytes = sparse_row_rs_region_bytes(self.max_rows_per_rank)
        self._pointers = CustomAllreduce.create_shared_buffer(nbytes, group=self._cpu_group)
        # Tags must read "empty" before any peer pushes.
        lib = CudaRTLibrary()
        lib.cudaMemset(ctypes.c_void_p(self._pointers[self.rank]), 0, nbytes)
        lib.cudaDeviceSynchronize()
        dist.barrier(group=self._cpu_group)
        self._local_base = self._pointers[self.rank]
        # Island pairs mirror b12x's 2x4 split: ranks 0-3 and 4-7, pair r ^ 4.
        self._pair_base = self._pointers[self.rank ^ 4]
        self._bases = torch.tensor(self._pointers, dtype=torch.int64, device=self.device)

    def _launch(
        self,
        schedule: Schedule,
        output: torch.Tensor,
        inp: torch.Tensor,
        timeout_ns: int,
        payload: str | None = None,
    ) -> None:
        from sglang.kernels.ops.communication.sparse_row_rs import (
            SPARSE_ROW_RS_PAYLOADS,
            sparse_row_rs_island_home_reduce,
            sparse_row_rs_island_home_reduce_packed,
            sparse_row_rs_island_proxy_reduce,
            sparse_row_rs_island_proxy_reduce_packed,
            sparse_row_rs_island_push,
            sparse_row_rs_island_push_packed,
            sparse_row_rs_push,
            sparse_row_rs_wait_reduce,
        )

        rows = self.max_rows_per_rank
        err_ptr = self._err.data_ptr()
        if schedule == Schedule.FLAT:
            sparse_row_rs_push(inp, self._bases, self.rank, rows)
            sparse_row_rs_wait_reduce(
                output, self._local_base, self.rank, rows, timeout_ns, err_ptr
            )
            return
        assert schedule == Schedule.ISLAND
        payload = self._payload if payload is None else payload
        if payload != "fp8":
            kind = SPARSE_ROW_RS_PAYLOADS[payload]
            sparse_row_rs_island_push_packed(inp, self._bases, self.rank, rows, kind)
            sparse_row_rs_island_proxy_reduce_packed(
                inp,
                self._local_base,
                self._pair_base,
                self.rank,
                rows,
                timeout_ns,
                err_ptr,
                kind,
            )
            sparse_row_rs_island_home_reduce_packed(
                output, inp, self._local_base, self.rank, rows, timeout_ns, err_ptr, kind
            )
            return
        sparse_row_rs_island_push(inp, self._bases, self.rank, rows)
        sparse_row_rs_island_proxy_reduce(
            inp, self._local_base, self._pair_base, self.rank, rows, timeout_ns, err_ptr
        )
        sparse_row_rs_island_home_reduce(
            output, inp, self._local_base, self.rank, rows, timeout_ns, err_ptr
        )

    def reduce_scatter(self, output: torch.Tensor, inp: torch.Tensor) -> bool:
        """Sum ``inp`` [8m, 5120] across ranks into ``output`` [m, 5120]; False if b12x should run."""
        schedule = self._schedules[output.shape[0]]
        _note_graph_combine(schedule)
        if schedule == Schedule.B12X:
            return False
        self._launch(schedule, output, inp, _WAIT_TIMEOUT_NS)
        return True

    def decline(self) -> bool:
        """Record a combine whose shape the sparse path cannot take; always False (b12x runs)."""
        _note_graph_combine(Schedule.B12X)
        return False

    def _synthetic_partials(self, m: int, src: int) -> torch.Tensor:
        """Seeded [8m, 5120] partial of rank ``src``; any rank can rebuild any rank's tensor."""
        gen = torch.Generator(device=self.device).manual_seed(7919 * (src + 1) + m)
        rows = self.world_size * m
        mag = torch.pow(
            10.0, torch.rand((rows, 1), generator=gen, device=self.device) * 3.0 - 2.0
        )
        x = torch.randn((rows, self.row_elems), generator=gen, device=self.device) * mag
        zero = torch.rand((rows, 1), generator=gen, device=self.device) < _ZERO_ROW_FRACTION
        real_rows = m - int(_PAD_ROW_FRACTION * m)
        pad = (torch.arange(rows, device=self.device) % m >= real_rows).unsqueeze(1)
        return x.masked_fill(zero | pad, 0.0).to(torch.bfloat16)

    def _own_rows(self, m: int, src: int) -> torch.Tensor:
        return self._synthetic_partials(m, src)[self.rank * m : (self.rank + 1) * m].float()

    def _exact_sum(self, m: int) -> torch.Tensor:
        total = torch.zeros((m, self.row_elems), dtype=torch.float32, device=self.device)
        for src in range(self.world_size):
            total += self._own_rows(m, src)
        return total

    def _b12x_two_island_model(self, m: int) -> torch.Tensor:
        """b12x's 2-island numerics at any m: per island, sum 4 FP8 round trips, round to bf16, requantize."""
        total = torch.zeros((m, self.row_elems), dtype=torch.float32, device=self.device)
        for island in range(2):
            part = torch.zeros_like(total)
            for src in range(4 * island, 4 * island + 4):
                part += _fp8_round_trip(self._own_rows(m, src))
            total += _fp8_round_trip(part.to(torch.bfloat16).float())
        return total.to(torch.bfloat16)

    def _separate(self, reference) -> None:
        """The collective that must sit between two sparse calls (one-row b12x all-gather)."""
        inp = torch.zeros((1, self.row_elems), dtype=torch.bfloat16, device=self.device)
        out = torch.empty(
            (self.world_size, self.row_elems), dtype=torch.bfloat16, device=self.device
        )
        reference.all_gather(out, inp)

    def _self_check(
        self, reference, schedule: Schedule, payload: str = "fp8"
    ) -> None:
        # Every rank issues the same collectives whatever it finds; failures raise at the end.
        errors = []
        for m in _timing_rows(self.max_rows_per_rank):
            inp = self._synthetic_partials(m, self.rank)
            exact = self._exact_sum(m)
            out_sparse = torch.empty((m, self.row_elems), dtype=torch.bfloat16, device=self.device)
            out_ref = torch.empty_like(out_sparse)
            self._separate(reference)
            self._launch(schedule, out_sparse, inp, _CHECK_TIMEOUT_NS, payload)
            torch.cuda.synchronize(self.device)
            self._separate(reference)
            reference.reduce_scatter(out_ref, inp)
            torch.cuda.synchronize(self.device)
            err_sparse = _rel_l2(out_sparse, exact)
            err_ref = _rel_l2(out_ref, exact)
            if payload != "fp8":
                errors += self._packed_errors(m, payload, out_sparse, err_sparse, err_ref)
                continue
            if schedule == Schedule.ISLAND:
                # Two quantization points like b12x 2-island, which b12x itself runs only from
                # SGLANG_OPT_SM120_B12X_TWOSHOT_2ISLAND_MIN_ROWS up.
                err_ref = max(err_ref, _rel_l2(self._b12x_two_island_model(m), exact))
            if not torch.isfinite(out_sparse).all().item():
                errors.append(f"non-finite output at m={m}")
            # FP8 e4m3 per-row quantization of 8 summands stays near 3% rel-L2.
            elif err_sparse > max(1.25 * err_ref, 1e-3) or err_sparse > 0.06:
                errors.append(
                    f"m={m}: {schedule.name.lower()} rel-L2 {err_sparse:.4f} vs b12x {err_ref:.4f}"
                )
        errors += self._stress(reference, schedule, payload)
        torch.cuda.synchronize(self.device)
        err = int(self._err.item())
        if err:
            errors.append(f"a wait timed out (error word {err:#x})")
        if errors:
            raise RuntimeError(f"{schedule.name.lower()} self-check failed: " + "; ".join(errors))

    def _packed_errors(
        self,
        m: int,
        payload: str,
        out: torch.Tensor,
        err_exact: float,
        err_b12x: float,
    ) -> list[str]:
        err_model = _rel_l2(out, self._island_payload_model(m, payload).float())
        if self.rank == 0:
            logger.info(
                "[moe-sparse-combine] m=%d island %s rel-L2 %.4f vs exact (b12x %.4f), %.4f vs its model",
                m,
                payload,
                err_exact,
                err_b12x,
                err_model,
            )
        if not torch.isfinite(out).all().item():
            return [f"non-finite {payload} output at m={m}"]
        if err_exact > _PACKED_REL_L2_BOUND[payload] or err_model > _PACKED_MODEL_REL_L2_BOUND:
            return [
                f"m={m}: island {payload} rel-L2 {err_exact:.4f} vs exact, {err_model:.4f} vs its model"
            ]
        return []

    def _island_payload_model(self, m: int, payload: str) -> torch.Tensor:
        """The island schedule's numerics with ``payload`` for this rank's rows: own and pair rows
        exact, other contributions round-tripped once, the pair's island sum requantized once."""
        round_trip = _packed_round_trip(payload)
        island = [(self.rank & 4) | i for i in range(4)]
        total = torch.zeros((m, self.row_elems), dtype=torch.float32, device=self.device)
        cross = torch.zeros_like(total)
        for src in island:
            rows = self._own_rows(m, src)
            total += rows if src == self.rank else round_trip(rows)
            peer = src ^ 4
            rows = self._own_rows(m, peer)
            cross += rows if peer == self.rank ^ 4 else round_trip(rows)
        # Island order on both sides: home i, then proxy i, summed in fp32 like the kernels.
        return (total + round_trip(cross)).to(torch.bfloat16)

    def _stress(
        self, reference, schedule: Schedule, payload: str = "fp8"
    ) -> list[str]:
        """Back-to-back calls with only the separating all-gather between them must repeat bit for bit."""
        m = min(96, self.max_rows_per_rank)
        inp = self._synthetic_partials(m, self.rank)
        first = torch.empty((m, self.row_elems), dtype=torch.bfloat16, device=self.device)
        out = torch.empty_like(first)
        mismatches = torch.zeros((), dtype=torch.int64, device=self.device)
        self._separate(reference)
        self._launch(schedule, first, inp, _CHECK_TIMEOUT_NS, payload)
        for _ in range(_STRESS_CALLS):
            self._separate(reference)
            self._launch(schedule, out, inp, _CHECK_TIMEOUT_NS, payload)
            mismatches += (out != first).sum()
        torch.cuda.synchronize(self.device)
        bad = mismatches.item()
        return [f"{bad} elements changed across {_STRESS_CALLS} repeated calls"] if bad else []

    def _measure(self, reference, island_ok: bool) -> dict[int, list[float]]:
        """Per bucket, microseconds of each Schedule (max over ranks of the mean); inf when not usable."""
        rows = _timing_rows(self.max_rows_per_rank)
        times = torch.full((len(rows), len(Schedule)), math.inf, dtype=torch.float64)
        for i, m in enumerate(rows):
            inp = self._synthetic_partials(m, self.rank)
            out = torch.empty((m, self.row_elems), dtype=torch.bfloat16, device=self.device)
            times[i, Schedule.B12X] = self._time_path(
                reference, lambda: reference.reduce_scatter(out, inp)
            )
            for schedule in (Schedule.FLAT, Schedule.ISLAND):
                if schedule == Schedule.ISLAND and not island_ok:
                    continue
                times[i, schedule] = self._time_path(
                    reference,
                    lambda s=schedule: self._launch(s, out, inp, _CHECK_TIMEOUT_NS),
                )
        dist.all_reduce(times, op=dist.ReduceOp.MAX, group=self._cpu_group)
        table = {m: times[i].tolist() for i, m in enumerate(rows)}
        if self.rank == 0:
            for m, t in table.items():
                logger.info(
                    "[moe-sparse-combine] m=%d island(%s) %.1f us, flat %.1f us, b12x %.1f us -> %s",
                    m,
                    self._payload,
                    t[Schedule.ISLAND],
                    t[Schedule.FLAT],
                    t[Schedule.B12X],
                    _fastest(t).name.lower(),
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
        return 1000.0 * sum(s.elapsed_time(e) for s, e in zip(starts, ends)) / _TIMING_REPS

    def close(self) -> None:
        if self._pointers is not None:
            from sglang.srt.distributed.device_communicators.custom_all_reduce import (
                CustomAllreduce,
            )

            CustomAllreduce.free_shared_buffer(self._pointers, group=self._cpu_group)
            self._pointers = None
        self._schedules = [Schedule.B12X] * (self.max_rows_per_rank + 1)


def _timing_rows(max_rows: int) -> list[int]:
    rows = [m for m in _TIMING_ROWS if m <= max_rows]
    return rows if rows else [max_rows]


def _fastest(times: list[float]) -> Schedule:
    """The faster sparse schedule if it beats b12x by the margin, else b12x."""
    sparse = min((Schedule.FLAT, Schedule.ISLAND), key=lambda s: times[s])
    if times[Schedule.B12X] >= _MIN_SPEEDUP * times[sparse]:
        return sparse
    return Schedule.B12X


def _schedules_by_rows(
    bucket_schedules: dict[int, Schedule],
    no_island: dict[int, Schedule],
    island_min_rows: int,
    max_rows: int,
) -> list[Schedule]:
    """Per row count (index 0 unused), the schedule of its nearest measured bucket; no island below island_min_rows."""
    buckets = sorted(bucket_schedules)
    schedules = [Schedule.B12X] * (max_rows + 1)
    for m in range(1, max_rows + 1):
        nearest = min(buckets, key=lambda b: abs(math.log(m / b)))
        table = bucket_schedules if m >= island_min_rows else no_island
        schedules[m] = table[nearest]
    return schedules


def _format_status(
    times: dict[int, list[float]], bucket_schedules: dict[int, Schedule]
) -> str:
    """e.g. "16:flat 2.80x 96:island 1.71x 384:b12x": per bucket, the schedule and its speedup over b12x."""
    parts = []
    for m, schedule in sorted(bucket_schedules.items()):
        t = times[m]
        if schedule == Schedule.B12X:
            parts.append(f"{m}:b12x")
        else:
            parts.append(f"{m}:{schedule.name.lower()} {t[Schedule.B12X] / t[schedule]:.2f}x")
    head = "on" if any(s != Schedule.B12X for s in bucket_schedules.values()) else "off (not faster)"
    return f"{head} [{' '.join(parts)}]"


def _fp8_round_trip(x: torch.Tensor) -> torch.Tensor:
    """Per-row e4m3 quantize + dequantize with sgl_per_token_quant_fp8 arithmetic, fp32 in and out."""
    amax = x.abs().amax(dim=-1, keepdim=True)
    scale = amax / 448.0
    inv = torch.where(amax > 0, 1.0 / scale, torch.zeros_like(scale))
    q = (x * inv).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.float() * scale


def _device_div(num: torch.Tensor, den: float) -> torch.Tensor:
    # CUDA torch multiplies by the rounded reciprocal of a Python-scalar divisor; the kernels divide.
    return num / torch.full_like(num, den)


def mxfp6_round_trip(x: torch.Tensor) -> torch.Tensor:
    """fp32 [n, 5120] through the island mxfp6 payload: e2m3 round to nearest even, one e8m0
    scale per 32 elements (the group max over 7.5 rounded up to a power of two)."""
    x = x.float()
    groups = x.view(x.shape[0], -1, 32)
    raw = _device_div(groups.abs().amax(dim=-1), 7.5).clamp_min(1e-30)
    scale = ((raw.view(torch.int32) + 0x007FFFFF) & 0x7F800000).view(torch.float32)
    v = groups * (torch.ones_like(scale) / scale).unsqueeze(-1)
    a = v.abs().clamp_max(7.5)
    step = torch.where(a < 2.0, 0.125, torch.where(a < 4.0, 0.25, 0.5))
    q = torch.round(a / step) * step
    values = torch.where(v < 0, -q, q) * scale.unsqueeze(-1)
    absent = ~(x.abs().amax(dim=-1, keepdim=True) >= 1e-30)
    return values.view_as(x).masked_fill(absent, 0.0)


def _packed_round_trip(payload: str):
    from sglang.srt.distributed.device_communicators.sparse_row_dispatch import (
        nvfp4_round_trip,
    )

    return {"nvfp4": nvfp4_round_trip, "mxfp6": mxfp6_round_trip}[payload]


def _rel_l2(out: torch.Tensor, exact: torch.Tensor) -> float:
    diff = (out.float() - exact).norm().item()
    return diff / max(exact.norm().item(), 1e-30)
