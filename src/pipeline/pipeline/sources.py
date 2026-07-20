"""Market-data sources that emit :class:`PriceTick` streams per asset.

Each source exposes ``asset_stream(asset) -> AsyncIterator[PriceTick]`` so a
per-asset :class:`~pipeline.feed_handler.FeedHandler` can own exactly one feed,
matching the "one microservice per asset" design.

Three sources ship:

* :class:`SyntheticFeed` — deterministic cointegrated data (no network); the
  default for ``--no-broker`` demos and CI.
* :class:`BinanceFeed`   — live crypto via Binance public REST seed + websocket
  trade stream (``--live`` demo).
* :class:`ReplayFeed` (in :mod:`pipeline.replay`) — historical CSV bars with
  injectable liquidity events for deterministic backtests.
"""

from __future__ import annotations

import asyncio
import time
from typing import AsyncIterator

import numpy as np
import pandas as pd

from .messages import PriceTick


class SyntheticFeed:
    """Replays a pre-generated price frame as independent per-asset streams.

    Each asset advances on its own timer with optional jitter, so ticks arrive
    *non-synchronously* — precisely the condition the math engine's last-known
    -state cache is designed to tolerate.
    """

    def __init__(
        self,
        prices: pd.DataFrame,
        interval: float = 0.01,
        jitter: float = 0.5,
        adv: "dict | float" = 1e7,
        seed: int = 0,
    ):
        # Contract: `prices` holds PRICE LEVELS (positive). If you have
        # log-prices, exponentiate before constructing the feed.
        self.prices = prices
        self.interval = interval
        self.jitter = jitter
        self.adv = adv
        self._rng = np.random.default_rng(seed)

    def _adv_for(self, asset: str) -> float:
        return self.adv[asset] if isinstance(self.adv, dict) else float(self.adv)

    async def asset_stream(self, asset: str) -> AsyncIterator[PriceTick]:
        col = self.prices[asset]
        adv = self._adv_for(asset)
        # per-asset phase so feeds are not lock-step
        await asyncio.sleep(self._rng.uniform(0, self.interval))
        for seq, (ts, price) in enumerate(col.items()):
            px = float(price)
            yield PriceTick(
                asset=asset,
                ts=time.time(),
                price=px,
                bid=px * 0.9999,
                ask=px * 1.0001,
                size=adv / 3900.0,
                adv=adv,
                seq=seq,
            )
            delay = self.interval * (1.0 + self.jitter * self._rng.random())
            await asyncio.sleep(delay)

    @property
    def assets(self) -> list[str]:
        return list(self.prices.columns)


class BinanceFeed:
    """Live crypto feed from Binance public endpoints (no API key required).

    * REST ``/api/v3/klines`` seeds recent history so the engine can warm up.
    * WebSocket ``<symbol>@trade`` streams live trades.

    Network failures raise a clear ``RuntimeError`` so the caller can fall back
    to the synthetic feed for an offline demo.
    """

    REST = "https://api.binance.com/api/v3/klines"
    WS = "wss://stream.binance.com:9443/ws"

    def __init__(self, symbols: "list[str] | None" = None, adv: float = 1e9):
        # default a small cointegration-friendly crypto basket
        self.symbols = symbols or ["BTCUSDT", "ETHUSDT", "BNBUSDT", "LTCUSDT"]
        self.adv = adv

    async def seed_history(self, symbol: str, limit: int = 500, interval: str = "1m") -> pd.Series:
        import aiohttp
        params = {"symbol": symbol.upper(), "interval": interval, "limit": limit}
        async with aiohttp.ClientSession() as s:
            async with s.get(self.REST, params=params, timeout=aiohttp.ClientTimeout(total=15)) as r:
                if r.status != 200:
                    raise RuntimeError(f"Binance REST {r.status} for {symbol}")
                data = await r.json()
        close = [float(row[4]) for row in data]
        idx = pd.to_datetime([row[0] for row in data], unit="ms")
        return pd.Series(close, index=idx, name=symbol.upper())

    async def asset_stream(self, asset: str) -> AsyncIterator[PriceTick]:
        import aiohttp
        sym = asset.lower()
        url = f"{self.WS}/{sym}@trade"
        try:
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(url, heartbeat=15) as ws:
                    seq = 0
                    async for msg in ws:
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            continue
                        import json
                        d = json.loads(msg.data)
                        px = float(d["p"])
                        yield PriceTick(
                            asset=asset.upper(),
                            ts=float(d["T"]) / 1000.0,
                            price=px,
                            bid=px,
                            ask=px,
                            size=float(d["q"]),
                            adv=self.adv,
                            seq=seq,
                        )
                        seq += 1
        except Exception as exc:  # noqa: BLE001 - surface a clean fallback signal
            raise RuntimeError(f"Binance websocket failed for {asset}: {exc}") from exc

    @property
    def assets(self) -> list[str]:
        return [s.upper() for s in self.symbols]
