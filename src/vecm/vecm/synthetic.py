"""Generate cointegrated systems with a *known* cointegrating vector.

Used by the test-suite (assert we recover the true β) and by the ``--no-broker``
demo (deterministic data without a network round-trip).

Construction (exact rank-1)
---------------------------
Pick a target cointegrating vector ``b`` (normalised so ``b[0] = 1``).  Then:

1. Draw ``k-1`` *independent* random walks ``Y_1 … Y_{k-1}`` — these are the
   common stochastic trends (the I(1) directions with no cointegration among
   them).
2. Draw a stationary AR(1) spread ``s_t`` (mean-reverting).
3. Solve the identity ``s_t = bᵀ Y_t`` for the remaining leg:
   ``Y_0 = s_t - Σ_{i≥1} b_i Y_i``.

By construction ``bᵀ Y_t = s_t`` is stationary, every ``Y_i`` is I(1), and the
*only* stationary linear combination is proportional to ``b`` — so the system
has cointegration rank exactly 1 with a β we chose.  Optionally inject a
structural break after ``break_at`` where leg 0 decouples into its own random
walk, destroying cointegration (drives the breakdown-protocol tests).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SyntheticSystem:
    prices: pd.DataFrame          # T x k  (interpret as log-prices)
    beta_true: np.ndarray         # k      normalised cointegrating vector
    spread: pd.Series             # the stationary combination bᵀ Y
    break_at: int | None = None   # row index where cointegration was destroyed


def generate_cointegrated_system(
    beta: "np.ndarray | list[float]" = (1.0, -0.5, -0.8),
    n: int = 1000,
    ar_rho: float = 0.85,
    spread_sigma: float = 1.0,
    trend_sigma: float = 1.0,
    drift: float = 0.02,
    base_level: float = 4.0,
    break_at: int | None = None,
    seed: int = 7,
    names: list[str] | None = None,
) -> SyntheticSystem:
    """Build a rank-1 cointegrated system with cointegrating vector ``beta``.

    Parameters
    ----------
    beta:
        Target cointegrating vector, length ``k``.  Automatically normalised so
        ``beta[0] == 1``.
    n:
        Number of observations.
    ar_rho:
        AR(1) coefficient of the stationary spread (``|rho| < 1``; closer to 1 ⇒
        slower mean reversion, longer half-life).
    spread_sigma, trend_sigma:
        Innovation std of the spread and of the common trends.
    drift:
        Per-step drift added to the common random walks (gives price-like slope).
    base_level:
        Additive constant so exponentiating gives positive "prices".
    break_at:
        If set, from this row onward leg 0 becomes an independent random walk,
        destroying cointegration (for breakdown tests).
    seed:
        RNG seed for reproducibility.
    names:
        Column names; default ``asset_0 … asset_{k-1}``.
    """
    rng = np.random.default_rng(seed)
    beta = np.asarray(beta, dtype=float)
    if abs(beta[0]) < 1e-12:
        raise ValueError("beta[0] must be non-zero (it is the normalising leg).")
    beta = beta / beta[0]
    k = len(beta)
    if names is None:
        names = [f"asset_{i}" for i in range(k)]

    # (1) common trends: k-1 independent random walks with mild drift
    trend_innov = rng.normal(drift, trend_sigma, size=(n, k - 1))
    trends = np.cumsum(trend_innov, axis=0)  # T x (k-1)

    # (2) stationary AR(1) spread
    s = np.zeros(n)
    eps = rng.normal(0.0, spread_sigma, size=n)
    for t in range(1, n):
        s[t] = ar_rho * s[t - 1] + eps[t]

    # (3) solve leg 0 so that bᵀ Y = s  =>  Y0 = s - Σ_{i>=1} b_i Y_i
    Y = np.zeros((n, k))
    Y[:, 1:] = trends
    Y[:, 0] = s - trends @ beta[1:]

    if break_at is not None and 0 < break_at < n:
        # Leg 0 goes its own way: replace the tail with an independent RW that
        # continues from the last cointegrated value.
        rw = np.cumsum(rng.normal(drift, trend_sigma, size=n - break_at))
        Y[break_at:, 0] = Y[break_at - 1, 0] + rw

    # shift to a positive "log-price"-ish level
    Y = Y + base_level

    idx = pd.date_range("2015-01-01", periods=n, freq="B")
    prices = pd.DataFrame(Y, columns=names, index=idx)
    spread = pd.Series(prices.values @ beta, index=idx, name="spread")
    return SyntheticSystem(prices=prices, beta_true=beta, spread=spread, break_at=break_at)
