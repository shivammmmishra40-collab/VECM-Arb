"""Rolling Johansen re-validation.

Cointegration is not forever.  A pair/basket that error-corrects for two years
can permanently decouple after an index reconstitution, a merger, a regime
change in rates, or a sector rotation.  Trading a *broken* spread is how
"stat-arb" books blow up: the position keeps getting added to as the z-score
screams "cheap", but there is no longer a spring pulling it back.

:class:`CointegrationMonitor` re-runs Johansen on a rolling window every time it
receives a fresh bar.  When the estimated rank falls below a configured
threshold it emits a :class:`BreakdownEvent`, which the backtester / live engine
wires to the *Cointegration Breakdown Protocol* (flatten everything, stop
trading the basket).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Optional

import numpy as np
import pandas as pd

from .johansen import run_johansen


@dataclass
class BreakdownEvent:
    """Raised when the rolling cointegration rank drops below threshold."""

    timestamp: object
    observed_rank: int
    required_rank: int
    eigenvalues: np.ndarray
    window_start: object
    window_end: object

    def __str__(self) -> str:
        return (
            f"BREAKDOWN @ {self.timestamp}: rank {self.observed_rank} < "
            f"required {self.required_rank} "
            f"(window {self.window_start}..{self.window_end}, "
            f"eig[0]={self.eigenvalues[0]:.4f})"
        )


@dataclass
class CointegrationMonitor:
    """Rolling cointegration health check.

    Parameters
    ----------
    window:
        Number of most-recent bars used for each re-test.
    required_rank:
        Minimum acceptable cointegration rank.  Falling below this fires a
        breakdown.  ``1`` means "at least one tradeable relationship must
        survive".
    recheck_every:
        Re-run the (relatively expensive) Johansen test only every N bars.
        The window still slides every bar; this just throttles computation.
    persistence:
        Number of *consecutive* failing re-tests required before a breakdown is
        declared.  A single noisy window losing significance is not a structural
        break; requiring persistence stops the protocol from whipsawing a book
        on a marginally-cointegrated basket.
    confidence, det_order, k_ar_diff:
        Passed through to :func:`run_johansen`.
    on_breakdown:
        Optional callback invoked with the :class:`BreakdownEvent`.
    cooldown:
        After a breakdown fires, suppress further events for this many bars so a
        single decoupling does not spam the protocol.
    """

    window: int = 252
    required_rank: int = 1
    recheck_every: int = 5
    persistence: int = 3
    confidence: float = 0.95
    det_order: int = 0
    k_ar_diff: int = 1
    on_breakdown: Optional[Callable[[BreakdownEvent], None]] = None
    cooldown: int = 20

    _buffer: Deque = field(default_factory=deque, init=False, repr=False)
    _timestamps: Deque = field(default_factory=deque, init=False, repr=False)
    _names: Optional[list] = field(default=None, init=False, repr=False)
    _bars_since_check: int = field(default=0, init=False, repr=False)
    _cooldown_left: int = field(default=0, init=False, repr=False)
    _consecutive_fail: int = field(default=0, init=False, repr=False)
    last_rank: Optional[int] = field(default=None, init=False, repr=False)
    broken: bool = field(default=False, init=False, repr=False)

    def prime(self, prices: pd.DataFrame) -> None:
        """Seed the monitor with a block of history (e.g. the training window)."""
        self._names = list(prices.columns)
        for ts, row in prices.iterrows():
            self._buffer.append(row.values.astype(float))
            self._timestamps.append(ts)
        while len(self._buffer) > self.window:
            self._buffer.popleft()
            self._timestamps.popleft()

    def update(self, timestamp, row: "pd.Series | np.ndarray | dict") -> Optional[BreakdownEvent]:
        """Feed one new bar; return a :class:`BreakdownEvent` if one fires."""
        values = self._coerce_row(row)
        self._buffer.append(values)
        self._timestamps.append(timestamp)
        while len(self._buffer) > self.window:
            self._buffer.popleft()
            self._timestamps.popleft()

        if self._cooldown_left > 0:
            self._cooldown_left -= 1

        self._bars_since_check += 1
        if len(self._buffer) < self.window or self._bars_since_check < self.recheck_every:
            return None
        self._bars_since_check = 0

        frame = pd.DataFrame(np.array(self._buffer), columns=self._names)
        try:
            res = run_johansen(
                frame,
                det_order=self.det_order,
                k_ar_diff=self.k_ar_diff,
                confidence=self.confidence,
            )
        except Exception:
            # Numerically degenerate window (e.g. a halted asset went flat):
            # treat as a loss of cointegration rather than crashing the engine.
            res_rank = 0
            eig = np.zeros(len(self._names))
        else:
            res_rank = res.rank
            eig = res.eigenvalues
        self.last_rank = res_rank

        if res_rank < self.required_rank:
            self._consecutive_fail += 1
        else:
            self._consecutive_fail = 0
            self.broken = False

        if (
            self._consecutive_fail >= self.persistence
            and self._cooldown_left == 0
        ):
            self.broken = True
            self._cooldown_left = self.cooldown
            event = BreakdownEvent(
                timestamp=timestamp,
                observed_rank=res_rank,
                required_rank=self.required_rank,
                eigenvalues=eig,
                window_start=self._timestamps[0],
                window_end=self._timestamps[-1],
            )
            if self.on_breakdown is not None:
                self.on_breakdown(event)
            return event
        return None

    def _coerce_row(self, row) -> np.ndarray:
        if isinstance(row, pd.Series):
            if self._names is None:
                self._names = list(row.index)
            return row[self._names].values.astype(float)
        if isinstance(row, dict):
            if self._names is None:
                self._names = list(row.keys())
            return np.array([row[n] for n in self._names], dtype=float)
        arr = np.asarray(row, dtype=float)
        if self._names is None:
            self._names = [f"asset_{i}" for i in range(len(arr))]
        return arr
