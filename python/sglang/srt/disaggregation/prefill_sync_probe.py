"""Diagnostic: where the PD prefill forward blocks the scheduler thread.

From launch `first_launch` on, the first `sync_launches` forwards run with torch's
sync debug mode and record the stack of every synchronizing CUDA call; the next
`sample_launches` forwards are sampled by a thread that reads the scheduler
thread's Python stack every `interval_s`. Both are logged once, on TP rank 0.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading
import time
import traceback
import warnings
from collections import Counter
from typing import Iterator, Optional

import torch

logger = logging.getLogger(__name__)

_SYNC_WARNING = "synchronizing CUDA operation"


def _frame_label(filename: str, lineno: int, name: str) -> str:
    parent = os.path.basename(os.path.dirname(filename))
    return f"{parent}/{os.path.basename(filename)}:{lineno}:{name}"


class PrefillSyncProbe:
    def __init__(
        self,
        *,
        first_launch: int,
        enabled: bool,
        sync_launches: int = 3,
        sample_launches: int = 100,
        interval_s: float = 0.002,
        depth: int = 9,
        top: int = 30,
    ):
        self._first = first_launch
        self._enabled = enabled and first_launch > 0
        self._sync_end = first_launch + sync_launches
        self._sample_end = self._sync_end + sample_launches
        self._interval_s = interval_s
        self._depth = depth
        self._top = top
        self._launch = 0
        self._sync_sites: Counter = Counter()
        self._samples: Counter = Counter()
        self._num_samples = 0
        self._sampling = threading.Event()
        self._target_ident: Optional[int] = None
        self._sampler: Optional[threading.Thread] = None

    @contextlib.contextmanager
    def observe_forward(self) -> Iterator[None]:
        self._launch += 1
        if not self._enabled or not (self._first <= self._launch < self._sample_end):
            yield
            return
        if self._launch < self._sync_end:
            with self._record_sync_sites():
                yield
        else:
            self._start_sampler()
            self._sampling.set()
            try:
                yield
            finally:
                self._sampling.clear()
        if self._launch == self._sync_end - 1:
            self._log_sync_sites()
        if self._launch == self._sample_end - 1:
            self._log_samples()

    @contextlib.contextmanager
    def _record_sync_sites(self) -> Iterator[None]:
        show = warnings.showwarning
        thread = threading.current_thread().name

        def record(message, category, filename, lineno, file=None, line=None):
            if _SYNC_WARNING not in str(message):
                show(message, category, filename, lineno, file, line)
                return
            stack = traceback.extract_stack()[:-1]
            stack = [f for f in stack if "/warnings.py" not in f.filename]
            labels = [_frame_label(f.filename, f.lineno, f.name) for f in stack]
            self._sync_sites[(thread, tuple(labels[-self._depth :]))] += 1

        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.showwarning = record
            torch.cuda.set_sync_debug_mode("warn")
            try:
                yield
            finally:
                torch.cuda.set_sync_debug_mode("default")

    def _start_sampler(self) -> None:
        if self._sampler is not None:
            return
        self._target_ident = threading.get_ident()
        self._sampler = threading.Thread(
            target=self._sample_loop, name="prefill-sync-probe", daemon=True
        )
        self._sampler.start()

    def _sample_loop(self) -> None:
        while self._launch < self._sample_end:
            if not self._sampling.wait(timeout=1.0):
                continue
            frame = sys._current_frames().get(self._target_ident)
            labels = []
            while frame is not None and len(labels) < self._depth:
                code = frame.f_code
                labels.append(_frame_label(code.co_filename, frame.f_lineno, code.co_name))
                frame = frame.f_back
            self._samples[tuple(reversed(labels))] += 1
            self._num_samples += 1
            time.sleep(self._interval_s)

    def _log_sync_sites(self) -> None:
        total = sum(self._sync_sites.values())
        logger.info(
            f"Prefill sync site: total={total} over launches "
            f"{self._first}-{self._sync_end - 1}"
        )
        for (thread, stack), n in self._sync_sites.most_common(self._top):
            logger.info(
                f"Prefill sync site: thread={thread} {' > '.join(stack)} [n={n}]"
            )

    def _log_samples(self) -> None:
        total = max(self._num_samples, 1)
        logger.info(
            f"Prefill sync probe: samples={self._num_samples} over launches "
            f"{self._sync_end}-{self._sample_end - 1}"
        )
        for stack, n in self._samples.most_common(self._top):
            logger.info(
                f"Prefill sync probe: {' > '.join(stack)} "
                f"[n={n} {100.0 * n / total:.1f}%]"
            )
