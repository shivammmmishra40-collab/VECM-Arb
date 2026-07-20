"""In-memory broker pub/sub semantics and the non-blocking math engine."""
import asyncio

import numpy as np
import pytest

from vecm import generate_cointegrated_system, VECMModel, CointegrationMonitor
from pipeline import InMemoryBroker, MathEngine, run_feed_handlers, ReplayFeed, LiquidityEvent
from pipeline.messages import PriceTick
from risk import Hedger


@pytest.mark.asyncio
async def test_inmemory_pub_sub_wildcard():
    broker = InMemoryBroker()
    await broker.connect()
    sub = broker.subscribe("prices.*")
    await broker.publish("prices.AAA", PriceTick("AAA", 1.0, 10.0).to_json())
    await broker.publish("other.channel", "ignored")
    ch, payload = await asyncio.wait_for(sub.__anext__(), timeout=1.0)
    assert ch == "prices.AAA"
    assert PriceTick.from_json(payload).asset == "AAA"
    # the non-matching channel must not be delivered
    got = await sub.get(timeout=0.1)
    assert got is None
    await broker.close()


@pytest.mark.asyncio
async def test_slow_subscriber_drops_not_blocks():
    broker = InMemoryBroker(maxsize=8)
    await broker.connect()
    sub = broker.subscribe("prices.*")
    # publish far more than the queue holds; publisher must never block
    for i in range(100):
        await asyncio.wait_for(
            broker.publish("prices.X", PriceTick("X", float(i), 1.0, seq=i).to_json()),
            timeout=0.5,
        )
    assert sub.dropped > 0, "expected oldest-drop overflow behaviour"
    await broker.close()


@pytest.mark.asyncio
async def test_engine_computes_on_own_clock_and_reweights():
    sysd = generate_cointegrated_system(
        beta=[1.0, -0.5, -0.8], n=500, seed=5, names=["A", "B", "C"]
    )
    logp = sysd.prices
    model = VECMModel.fit(logp.iloc[:250], rank=1)
    hedger = Hedger(logp.diff().dropna())

    broker = InMemoryBroker()
    await broker.connect()
    feed = ReplayFeed(prices=logp.iloc[250:], interval=0.001, jitter=0.5,
                      adv={a: 1e7 for a in logp.columns})
    feed.add_event(LiquidityEvent("B", start=20, duration=60, kind="illiquid", adv_shock=0.05))

    mon = CointegrationMonitor(window=200, required_rank=1, recheck_every=20, persistence=3)
    mon.prime(logp.iloc[:250])
    eng = MathEngine(broker, model, assets=list(logp.columns), tick_interval=0.01,
                     monitor=mon, hedger=hedger, zscore_window=30)

    feed_tasks = await run_feed_handlers(list(logp.columns), feed, broker, max_ticks=200)
    await eng.run(max_ticks=60)
    for t in feed_tasks:
        t.cancel()
    await broker.close()

    assert len(eng.signals) == 60
    # while B is flagged illiquid, the engine must produce a reweighted signal
    assert any("reweight" in s.note for s in eng.signals), \
        "engine never re-hedged around the illiquid leg"
    # every signal carries a full weight vector
    for s in eng.signals:
        assert set(s.target_weights) == {"A", "B", "C"}
