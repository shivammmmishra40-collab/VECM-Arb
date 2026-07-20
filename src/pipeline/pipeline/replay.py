"""Deterministic CSV replay with injectable liquidity events.

Streams historical bars from a wide CSV (``date`` index + one column per asset)
as per-asset :class:`PriceTick` streams.  Because a real book has stress events
we let the operator *inject* them on a schedule so the risk engine and the
breakdown protocol can be exercised deterministically:

* **halt**            — asset stops trading for ``duration`` bars.
* **illiquid**        — spreads widen / ADV collapses for a span.
* **hard_to_borrow**  — short leg becomes un-shortable for a span.

Events are attached per asset as ``LiquidityEvent`` records and stamped onto the
emitted ticks' flags.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import AsyncIterator

import numpy as np
import pandas as pd

from .messages import PriceTick


@dataclass
class LiquidityEvent:
    """A scheduled stress event for one asset."""

    asset: str
    start: int                      # bar index (into the replay frame)
    duration: int                   # number of bars it persists
    kind: str = "halt"              # "halt" | "illiquid" | "hard_to_borrow"
    adv_shock: float = 0.1          # ADV multiplier while "illiquid"

    def active(self, i: int) -> bool:
        return self.start <= i < self.start + self.duration


@dataclass
class ReplayFeed:
    """Streams a price frame with per-asset injected liquidity events."""

    prices: pd.DataFrame
    interval: float = 0.01
    jitter: float = 0.3
    adv: "dict | float" = 1e7
    events: list = field(default_factory=list)
    seed: int = 0
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self):
        self._rng = np.random.default_rng(self.seed)

    @classmethod
    def from_csv(cls, path: str, date_col: str = "date", **kwargs) -> "ReplayFeed":
        df = pd.read_csv(path)
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col])
            df = df.set_index(date_col)
        return cls(prices=df.astype(float), **kwargs)

    def add_event(self, event: LiquidityEvent) -> "ReplayFeed":
        self.events.append(event)
        return self

    def _events_for(self, asset: str) -> list:
        return [e for e in self.events if e.asset == asset]

    def _adv_for(self, asset: str) -> float:
        return self.adv[asset] if isinstance(self.adv, dict) else float(self.adv)

    async def asset_stream(self, asset: str) -> AsyncIterator[PriceTick]:
        col = self.prices[asset]
        base_adv = self._adv_for(asset)
        evs = self._events_for(asset)
        await asyncio.sleep(self._rng.uniform(0, self.interval))
        last_px = None
        for i, (ts, raw) in enumerate(col.items()):
            price = float(raw)   # contract: `prices` holds price LEVELS
            halted = any(e.active(i) and e.kind == "halt" for e in evs)
            illiquid = any(e.active(i) and e.kind == "illiquid" for e in evs)
            htb = any(e.active(i) and e.kind == "hard_to_borrow" for e in evs)

            adv = base_adv
            if illiquid:
                shock = min((e.adv_shock for e in evs if e.active(i) and e.kind == "illiquid"),
                            default=0.1)
                adv = base_adv * shock

            if halted:
                # a halted feed publishes its last-known price frozen (or nothing);
                # we publish the stale price with halted=True so the engine's cache
                # keeps the last good state and the risk engine can react.
                px = last_px if last_px is not None else price
            else:
                px = price
                last_px = px

            spread_bps = 30.0 if illiquid else 1.0
            yield PriceTick(
                asset=asset,
                ts=time.time(),
                price=px,
                bid=px * (1 - spread_bps / 2e4),
                ask=px * (1 + spread_bps / 2e4),
                size=adv / 3900.0,
                adv=adv,
                halted=halted,
                illiquid=illiquid,
                hard_to_borrow=htb,
                seq=i,
            )
            delay = self.interval * (1.0 + self.jitter * self._rng.random())
            await asyncio.sleep(delay)

    @property
    def assets(self) -> list[str]:
        return list(self.prices.columns)
