"""Johansen wrapper recovers a KNOWN cointegrating vector on synthetic data."""
import numpy as np
import pytest

from vecm import generate_cointegrated_system, run_johansen, VECMModel


def test_rank_one_detected():
    sysd = generate_cointegrated_system(beta=[1.0, -0.5, -0.8], n=1000, seed=1)
    res = run_johansen(sysd.prices, det_order=0, k_ar_diff=1)
    assert res.rank == 1, f"expected rank 1, got {res.rank}\n{res.summary()}"


def test_beta_recovery_matches_truth():
    true_beta = np.array([1.0, -0.5, -0.8])
    sysd = generate_cointegrated_system(beta=true_beta, n=1500, seed=2)
    res = run_johansen(sysd.prices, det_order=0, k_ar_diff=1)
    recovered = res.cointegrating_vector(0, normalize_on=0)
    np.testing.assert_allclose(recovered, true_beta, atol=0.08)


def test_vecm_model_hedge_ratio_recovery():
    true_beta = np.array([1.0, -0.7, 0.4, -0.9])
    sysd = generate_cointegrated_system(beta=true_beta, n=2000, seed=3)
    model = VECMModel.fit(sysd.prices, rank=1)
    np.testing.assert_allclose(model.hedge_ratios.values, true_beta, atol=0.1)


def test_alpha_implies_mean_reversion():
    sysd = generate_cointegrated_system(beta=[1.0, -0.6, 0.3], n=1500, ar_rho=0.8, seed=4)
    model = VECMModel.fit(sysd.prices, rank=1)
    # dominant relation must mean-revert => finite, positive half-life
    hl = model.half_life()
    assert 0 < hl < 200, f"implausible half-life {hl}"


def test_no_cointegration_gives_rank_zero():
    # three independent random walks -> no cointegration
    rng = np.random.default_rng(0)
    import pandas as pd
    walks = np.cumsum(rng.normal(size=(1000, 3)), axis=0) + 5.0
    df = pd.DataFrame(walks, columns=["a", "b", "c"])
    res = run_johansen(df, det_order=0, k_ar_diff=1)
    assert res.rank == 0, f"expected rank 0 for independent walks, got {res.rank}"
