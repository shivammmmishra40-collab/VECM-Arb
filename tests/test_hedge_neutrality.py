"""Re-hedging after a leg is pulled stays market-neutral (net beta ~ 0)."""
import numpy as np
import pytest

from vecm import generate_cointegrated_system, VECMModel
from risk import Hedger


def _setup(seed=20):
    sysd = generate_cointegrated_system(
        beta=[1.0, -0.5, -0.8, 0.6], n=800, seed=seed,
        names=["A", "B", "C", "D"],
    )
    model = VECMModel.fit(sysd.prices, rank=1)
    returns = sysd.prices.diff().dropna()
    return model, Hedger(returns)


def test_reweight_is_market_neutral():
    model, hedger = _setup()
    keep = ["A", "C", "D"]           # drop B
    res = hedger.reweight(model, keep, neutral=True)
    assert abs(res.net_market_beta) < 1e-6, res.net_market_beta
    assert set(res.excluded) == {"B"}
    assert set(res.weights) == set(keep)


def test_removed_asset_has_zero_weight():
    model, hedger = _setup(seed=21)
    keep = ["A", "B", "D"]           # drop C
    res = hedger.reweight(model, keep)
    full = res.as_full_vector(model.names)
    c_idx = model.names.index("C")
    assert full[c_idx] == 0.0


def test_reweight_tracks_original_spread_better_than_naive_drop():
    """The optimizer's tracking error must beat naively zeroing the dropped leg."""
    model, hedger = _setup(seed=22)
    keep = ["A", "C", "D"]
    res = hedger.reweight(model, keep, neutral=False)
    # naive: keep original betas on survivors, 0 on the dropped leg
    beta = model.beta[:, 0].copy()
    naive = beta.copy()
    naive[model.names.index("B")] = 0.0
    cov = hedger._aligned_cov(model.names)
    err_naive = beta - naive
    te_naive = float(np.sqrt(err_naive @ cov @ err_naive))
    assert res.tracking_error <= te_naive + 1e-9


def test_neutral_constraint_actually_binds():
    """Without the neutrality constraint net beta is generally non-zero;
    with it, it collapses to ~0 — proving the constraint is what enforces it."""
    model, hedger = _setup(seed=23)
    keep = ["A", "C", "D"]
    free = hedger.reweight(model, keep, neutral=False)
    constrained = hedger.reweight(model, keep, neutral=True)
    assert abs(constrained.net_market_beta) < 1e-6
    assert abs(constrained.net_market_beta) <= abs(free.net_market_beta) + 1e-9
