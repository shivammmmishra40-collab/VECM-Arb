"""Per-asset feed handler microservice.

One :class:`FeedHandler` owns exactly one asset's data source and republishes
its ticks onto the broker channel ``prices.<ASSET>``.  Handlers are fully
independent asyncio tasks: if one feed stalls or dies, the others (and the math
engine) keep running.  :func:`run_feed_handlers` fans out one handler per asset.
"""

from __future__ import annotations

import asyncio
import logging

from .broker import Broker
from .messages import PriceTick

log = logging.getLogger("pipeline.feed")

PRICE_CHANNEL = "prices.{asset}"


class FeedHandler:
    """Bridges a single asset's async tick stream onto the broker."""

    def __init__(self, asset: str, source, broker: Broker):
        self.asset = asset
        self.source = source
        self.broker = broker
        self.published = 0

    async def run(self, max_ticks: int | None = None) -> None:
        try:
            async for tick in self.source.asset_stream(self.asset):
                await self.broker.publish(
                    PRICE_CHANNEL.format(asset=self.asset), tick.to_json()
                )
                self.published += 1
                if max_ticks is not None and self.published >= max_ticks:
                    break
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - a dead feed must not take down the fleet
            log.exception("feed handler for %s crashed", self.asset)


async def run_feed_handlers(
    assets: list[str],
    source,
    broker: Broker,
    max_ticks: int | None = None,
) -> list[asyncio.Task]:
    """Spawn one :class:`FeedHandler` task per asset and return the tasks."""
    handlers = [FeedHandler(a, source, broker) for a in assets]
    tasks = [asyncio.create_task(h.run(max_ticks=max_ticks), name=f"feed-{h.asset}")
             for h in handlers]
    return tasks
