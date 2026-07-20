"""The math engine: non-blocking subscriber that computes on its own clock.

Design goals (straight from the brief):

* **Never block on any single feed.**  A background consumer task drains
  ``prices.*`` into a per-asset *last-known-state cache*.  The signal loop runs
  on an independent timer and reads the cache snapshot — a slow or dead feed
  just means its entry is a little stale, never a stall.
* **Non-synchronous data.**  Assets tick at different rates; we always compute
  from the most recent state of each, exactly like a real cross-asset desk.
* **React to liquidity events.**  If a cached tick is flagged
  halted/illiquid/hard-to-borrow, the engine asks the (injected) hedger to
  recompute market-neutral weights over the surviving legs.
* **Cointegration health.**  Each compute tick feeds the rolling monitor; a
  breakdown flips the engine into a flat, do-not-trade state.
"""

from __future__ import annotations

import asyncio
import logging
import time

import numpy as np

from vecm import VECMModel, CointegrationMonitor, BreakdownEvent

from .broker import Broker
from .messages import PriceTick, SignalMessage

log = logging.getLogger("pipeline.engine")

SIGNAL_CHANNEL = "signals"


class MathEngine:
    def __init__(
        self,
        broker: Broker,
        model: VECMModel,
        assets: list[str],
        tick_interval: float = 0.05,
        monitor: CointegrationMonitor | None = None,
        hedger=None,
        zscore_window: int | None = None,
        on_signal=None,
    ):
        self.broker = broker
        self.model = model
        self.assets = list(assets)
        self.tick_interval = tick_interval
        self.monitor = monitor
        self.hedger = hedger            # optional object with .reweight(model, keep, ref_prices)
        self.zscore_window = zscore_window
        self.on_signal = on_signal

        self.cache: dict[str, PriceTick] = {}
        self.broken = False
        self.signals: list[SignalMessage] = []
        self._sub = None
        self._consumer_task = None
        # rolling spread buffer for windowed z-score
        self._spread_hist: list[float] = []
        # per-asset {seq: price} used to reconstruct sequence-ALIGNED bars for
        # the cointegration monitor (the async cache is fine for signals, but
        # Johansen must see synchronised cross-asset bars).
        self._seqmap: dict[str, dict[int, float]] = {a: {} for a in self.assets}
        self._aligned_next = 0

    # -- lifecycle ----------------------------------------------------------
    async def start(self) -> None:
        self._sub = self.broker.subscribe("prices.*")
        self._consumer_task = asyncio.create_task(self._consume(), name="engine-consumer")

    async def _consume(self) -> None:
        """Continuously fold incoming ticks into the last-known-state cache."""
        try:
            async for _channel, payload in self._sub:
                if not payload:
                    continue
                try:
                    tick = PriceTick.from_json(payload)
                except Exception:
                    continue
                self.cache[tick.asset] = tick
                if tick.asset in self._seqmap:
                    self._seqmap[tick.asset][tick.seq] = tick.price
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("engine consumer stopped unexpectedly")

    async def stop(self) -> None:
        if self._consumer_task:
            self._consumer_task.cancel()
            try:
                await self._consumer_task
            except asyncio.CancelledError:
                pass
        if self._sub is not None:
            await self._sub.aclose()

    # -- compute ------------------------------------------------------------
    def _price_vector(self):
        """Assemble the current best-known price for every asset, or None."""
        if not all(a in self.cache for a in self.assets):
            return None
        return np.array([self.cache[a].price for a in self.assets], dtype=float)

    def _flagged(self) -> list[str]:
        out = []
        for a in self.assets:
            t = self.cache.get(a)
            if t is not None and (t.halted or t.illiquid or t.hard_to_borrow):
                out.append(a)
        return out

    def _advance_monitor(self, max_bars: int = 32) -> None:
        """Feed the monitor every cross-asset bar that is now complete.

        A bar ``s`` is complete once *every* asset has published sequence ``s``.
        This turns the non-synchronous tick stream back into synchronised bars
        so the rolling Johansen test sees coherent cross-asset observations.
        """
        processed = 0
        while processed < max_bars:
            s = self._aligned_next
            if not all(s in self._seqmap[a] for a in self.assets):
                break
            px = np.array([self._seqmap[a][s] for a in self.assets], dtype=float)
            for a in self.assets:            # release consumed prices
                self._seqmap[a].pop(s, None)
            self._aligned_next += 1
            processed += 1
            if np.any(px <= 0):
                continue
            ev = self.monitor.update(time.time(), dict(zip(self.assets, np.log(px))))
            if isinstance(ev, BreakdownEvent):
                self.broken = True
                log.warning("%s", ev)

    def compute_once(self) -> SignalMessage | None:
        """One signal computation from the current cache snapshot."""
        px = self._price_vector()
        if px is None:
            return None

        # log-prices to match the fitted model space
        logpx = np.log(px)
        spread = float(logpx @ self.model.beta[:, 0])

        # z-score: rolling if configured, else fit-time normalisation
        self._spread_hist.append(spread)
        if self.zscore_window and len(self._spread_hist) >= self.zscore_window:
            recent = np.array(self._spread_hist[-self.zscore_window:])
            z = float((spread - recent.mean()) / (recent.std(ddof=1) or 1.0))
        else:
            z = float((spread - self.model.const_spread_mean) /
                      (self.model.const_spread_std or 1.0))

        # cointegration health: process any newly-completed ALIGNED bars.
        if self.monitor is not None:
            self._advance_monitor()

        # weights: default hedge ratios; recompute if a leg is impaired
        flagged = self._flagged()
        weights = dict(zip(self.assets, self.model.beta[:, 0]))
        note = ""
        if self.broken:
            weights = {a: 0.0 for a in self.assets}
            note = "breakdown-flat"
        elif flagged and self.hedger is not None:
            keep = [a for a in self.assets if a not in flagged]
            if len(keep) >= 2:
                try:
                    rw = self.hedger.reweight(self.model, keep)
                    weights = {a: 0.0 for a in self.assets}
                    weights.update(rw.weights)
                    note = f"reweighted:excl={','.join(flagged)}"
                except Exception:  # noqa: BLE001
                    note = f"reweight-failed:excl={','.join(flagged)}"
            else:
                weights = {a: 0.0 for a in self.assets}
                note = "too-few-legs-flat"

        sig = SignalMessage(
            ts=time.time(),
            spread=spread,
            zscore=z,
            rank=(self.monitor.last_rank if self.monitor else self.model.rank),
            target_weights=weights,
            breakdown=self.broken,
            note=note,
        )
        return sig

    async def run(self, duration: float | None = None, max_ticks: int | None = None) -> None:
        """Run the compute loop on the engine's own clock."""
        await self.start()
        start = time.time()
        n = 0
        try:
            while True:
                await asyncio.sleep(self.tick_interval)
                sig = self.compute_once()
                if sig is not None:
                    self.signals.append(sig)
                    await self.broker.publish(SIGNAL_CHANNEL, sig.to_json())
                    if self.on_signal is not None:
                        self.on_signal(sig)
                    n += 1
                if max_ticks is not None and n >= max_ticks:
                    break
                if duration is not None and (time.time() - start) >= duration:
                    break
        finally:
            await self.stop()
