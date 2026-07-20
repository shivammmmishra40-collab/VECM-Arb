"""Market-impact and cost math: square-root law and monotonicity."""
import numpy as np
import pytest

from backtest import CostModel
from backtest.costs import CostParams


def test_sqrt_impact_scaling():
    """impact ∝ σ·sqrt(Q/ADV): 4x the order size ⇒ 2x the per-share impact frac."""
    cm = CostModel()
    adv, sigma, price = 1e7, 0.02, 100.0
    q1, q2 = 1e5, 4e5
    c1 = cm.impact_cost("X", q1, adv, sigma, price)
    c2 = cm.impact_cost("X", q2, adv, sigma, price)
    # cost = frac·Q·price with frac ∝ sqrt(Q); so cost ratio = (Q2/Q1)^1.5
    expected_ratio = (q2 / q1) ** 1.5
    assert c2 / c1 == pytest.approx(expected_ratio, rel=1e-9)


def test_impact_formula_exact():
    cm = CostModel(default=CostParams(impact_eta=0.5))
    adv, sigma, price, q = 1e7, 0.02, 50.0, 2e5
    frac = 0.5 * sigma * np.sqrt(q / adv)
    expected = frac * q * price
    assert cm.impact_cost("X", q, adv, sigma, price) == pytest.approx(expected)


def test_impact_grows_with_volatility():
    cm = CostModel()
    base = cm.impact_cost("X", 1e5, 1e7, 0.01, 100.0)
    high = cm.impact_cost("X", 1e5, 1e7, 0.04, 100.0)
    assert high == pytest.approx(4 * base)


def test_fee_cost_bps():
    cm = CostModel(default=CostParams(taker_fee_bps=2.0), taker=True)
    # 1bp = 1e-4; 2bps on $1,000,000 notional = $200
    assert cm.fee_cost("X", 1_000_000) == pytest.approx(200.0)


def test_borrow_accrual_daily():
    cm = CostModel(default=CostParams(borrow_bps_yr=252.0, trading_days=252))
    # 252 bps/yr over 1 trading day on $1,000,000 short => 1 bp = $100
    assert cm.borrow_cost("X", -1_000_000, days=1.0) == pytest.approx(100.0)


def test_hard_to_borrow_penalty():
    cm = CostModel(default=CostParams(borrow_bps_yr=50.0, htb_borrow_bps_yr=500.0))
    normal = cm.borrow_cost("X", -1_000_000, days=1.0, hard_to_borrow=False)
    htb = cm.borrow_cost("X", -1_000_000, days=1.0, hard_to_borrow=True)
    assert htb == pytest.approx(10 * normal)


def test_zero_adv_no_impact():
    cm = CostModel()
    assert cm.impact_cost("X", 1e5, 0.0, 0.02, 100.0) == 0.0
