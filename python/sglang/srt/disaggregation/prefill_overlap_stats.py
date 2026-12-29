from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Optional

logger = logging.getLogger(__name__)


class PrefillOverlapStats:
    """Launch counts and host-time split of the PD prefill overlap loop.

    `overlapped` counts launches made while an older result was still unprocessed;
    `gpu_busy` counts those whose older forward was still running on the device.
    `result_first` counts results processed ahead of the next launch, `launch_first`
    the launches that went ahead of an older result (equal to `overlapped`).
    """

    def __init__(self, *, enabled: bool, log_every: int = 50):
        self._enabled = enabled
        self._log_every = log_every
        self.launched = 0
        self.overlapped = 0
        self.gpu_busy = 0
        self.result_first = 0
        self.launch_first = 0
        # Host seconds since the last log line.
        self._sched_s = 0.0
        self._launch_s = 0.0
        self._wait_s = 0.0
        self._result_s = 0.0
        # id(result) -> host time its launch returned; a few entries, FIFO.
        self._launch_end: OrderedDict[int, float] = OrderedDict()
        # Host seconds from a launch's return to its result processing, by whether
        # that result went first; the delay before the batch's KV send.
        self._send_delay_s = {True: 0.0, False: 0.0}
        self._send_delay_n = {True: 0, False: 0}

    def on_result(
        self,
        *,
        result: object,
        result_first: bool,
        wait_start: float,
        wait_s: float,
        result_s: float,
    ) -> None:
        self.result_first += result_first
        self._wait_s += wait_s
        self._result_s += result_s
        launch_end = self._launch_end.pop(id(result), None)
        if launch_end is not None:
            self._send_delay_s[result_first] += wait_start + wait_s - launch_end
            self._send_delay_n[result_first] += 1

    def on_launch(
        self,
        *,
        result: object,
        older_unprocessed: bool,
        older_running: bool,
        sched_s: float,
        launch_s: float,
        launch_end: float,
    ) -> None:
        self.launched += 1
        self.overlapped += older_unprocessed
        self.launch_first += older_unprocessed
        self.gpu_busy += older_running
        self._sched_s += sched_s
        self._launch_s += launch_s
        self._launch_end[id(result)] = launch_end
        # Results drained outside the loop (pause) never come back here.
        while len(self._launch_end) > 4:
            self._launch_end.popitem(last=False)
        if self.launched % self._log_every == 0:
            self._log()

    def _send_delay_ms(self, result_first: bool) -> str:
        n = self._send_delay_n[result_first]
        if n == 0:
            return "- (n=0)"
        return f"{self._send_delay_s[result_first] * 1e3 / n:.1f} (n={n})"

    def _log(self) -> None:
        if self._enabled:
            to_ms = 1e3 / self._log_every
            logger.info(
                f"Prefill overlap: launched={self.launched}, "
                f"overlapped={self.overlapped}, gpu_busy={self.gpu_busy}, "
                f"result_first={self.result_first}, "
                f"launch_first={self.launch_first}, "
                f"host ms/launch sched={self._sched_s * to_ms:.1f} "
                f"launch={self._launch_s * to_ms:.1f} "
                f"wait={self._wait_s * to_ms:.1f} "
                f"result={self._result_s * to_ms:.1f}, "
                f"send ms after launch rf={self._send_delay_ms(True)} "
                f"lf={self._send_delay_ms(False)}"
            )
        self._sched_s = self._launch_s = self._wait_s = self._result_s = 0.0
        self._send_delay_s = {True: 0.0, False: 0.0}
        self._send_delay_n = {True: 0, False: 0}


class ResultFirstPolicy:
    """Whether the PD prefill overlap loop processes the oldest result before the
    next launch. Its inputs are identical on every TP/CP rank, so all ranks agree.

    An empty waiting queue after forming the next batch means the prefill has no
    backlog: sending the older batch's KV now beats keeping the device fed. An
    older batch with a chunked request keeps launch-first: its result tells a
    continuing chunk from a yield by `inflight_steps`, which counts the next
    batch only once that batch is launched.
    """

    def __init__(self, *, enabled: bool, ab_launches: int, log_switches: bool):
        self.enabled = enabled
        self._ab_launches = ab_launches
        self._log_switches = log_switches
        self._window_on: Optional[bool] = None

    def applies(
        self,
        *,
        launched: int,
        has_pending_result: bool,
        older_has_chunked_req: bool,
        waiting_queue_empty: bool,
    ) -> bool:
        return (
            self._is_window_on(launched)
            and has_pending_result
            and not older_has_chunked_req
            and waiting_queue_empty
        )

    def _is_window_on(self, launched: int) -> bool:
        if not self.enabled:
            return False
        if self._ab_launches <= 0:
            return True
        # Starts on, so the first requests after startup take the new order.
        on = (launched // self._ab_launches) % 2 == 0
        if on != self._window_on:
            self._window_on = on
            if self._log_switches:
                logger.info(
                    f"Prefill result-first A/B: {'on' if on else 'off'} "
                    f"from launch={launched}"
                )
        return on
