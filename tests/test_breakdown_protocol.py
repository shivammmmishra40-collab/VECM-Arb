"""The rolling monitor fires a BreakdownEvent when cointegration dies, and the
backtester liquidates on it."""
import numpy as np
import pytest

from vecm import generate_cointegrated_system, CointegrationMonitor, BreakdownEvent
from backtest import Backtester, BacktestConfig, CostModel


def test_monitor_fires_on_structural_break():
    # cointegrated for the first half, then leg 0 decouples into its own walk
    sysd = generate_cointegrated_system(
        beta=[1.0, -0.5, -0.8], n=900, break_at=500, ar_rho=0.7, seed=10
    )
    events = []
    mon = CointegrationMonitor(
        window=250, required_rank=1, recheck_every=5, persistence=2,
        on_breakdown=events.append,
    )
    mon.prime(sysd.prices.iloc[:250])
    for ts, row in sysd.prices.iloc[250:].iterrows():
        mon.update(ts, row)
    assert events, "monitor never fired despite a structural break"
    assert isinstance(events[0], BreakdownEvent)
    # the first breakdown should land after the break point, not before it
    break_ts = sysd.prices.index[500]
    assert events[0].timestamp >= break_ts


def test_monitor_stable_while_cointegrated():
    sysd = generate_cointegrated_system(beta=[1.0, -0.5, -0.8], n=800, ar_rho=0.7, seed=11)
    events = []
    mon = CointegrationMonitor(
        window=250, required_rank=1, recheck_every=5, persistence=3,
        on_breakdown=events.append,
    )
    mon.prime(sysd.prices.iloc[:250])
    for ts, row in sysd.prices.iloc[250:].iterrows():
        mon.update(ts, row)
    # a healthy, strongly-cointegrated series should not trip the protocol
    assert len(events) == 0, f"false breakdown(s): {[str(e) for e in events]}"


def test_backtester_liquidates_on_breakdown():
    sysd = generate_cointegrated_system(
        beta=[1.0, -0.5, -0.8], n=900, break_at=500, ar_rho=0.7, seed=12
    )
    cfg = BacktestConfig(
        capital=1_000_000, entry_z=1.0, exit_z=0.3, train_window=250,
        zscore_window=40, det_order=0, monitor_window=250, recheck_every=5,
        persistence=2, use_monitor=True,
    )
    res = Backtester(sysd.prices, CostModel(), cfg, adv=1e7).run()
    assert res.breakdown_events, "no breakdown detected in backtest"
    # after the first breakdown the book must be flat on the breakdown bar
    ev_ts = res.breakdown_events[0].timestamp
    pos_after = res.positions.loc[ev_ts]
    assert np.allclose(pos_after.values, 0.0), "positions not liquidated on breakdown"
