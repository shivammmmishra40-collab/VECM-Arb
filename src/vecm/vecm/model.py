"""Vector Error-Correction Model: hedge ratios, speed of adjustment, spread.

Given a basket that Johansen says is cointegrated with rank ``r``, we fit a VECM

    ΔY_t = α βᵀ Y_{t-1} + Σ_i Γ_i ΔY_{t-i} + μ + ε_t

and read off the two economically meaningful matrices:

* **β** (``k×r``) — the *cointegrating vectors* / hedge ratios.  ``βᵀ Y_t`` is the
  stationary spread we trade.  Normalising ``β`` so the first leg is ``1``
  turns the other entries into "units of asset j to short per unit of asset 0".
* **α** (``k×r``) — the *speed of adjustment* (loadings).  ``α_j`` says how
  aggressively asset ``j`` is pulled back when the spread ``βᵀ Y_{t-1}`` is away
  from equilibrium.  Sign matters: a correctly-specified relation has the
  spread's own error-correction term negative (mean reversion).  The half-life
  of a shock is ``-ln(2) / ln(1 + α·β)`` for the dominant relation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import VECM

from .johansen import JohansenResult, run_johansen


@dataclass
class VECMModel:
    """A fitted VECM plus convenience accessors for the trading layer.

    The object is deliberately picklable / broadcastable: it stores the plain
    numpy ``alpha``, ``beta`` matrices and the asset names, so the math engine
    can ship it over the broker to workers.
    """

    names: list[str]
    beta: np.ndarray            # k x r  cointegrating vectors (hedge ratios)
    alpha: np.ndarray           # k x r  speed of adjustment
    rank: int
    k_ar_diff: int
    const_spread_mean: float    # in-sample mean of the traded spread
    const_spread_std: float     # in-sample std  of the traded spread
    _statsmodels_res: object = None  # retained for diagnostics; may be None after transport

    # ---- construction -----------------------------------------------------
    @classmethod
    def fit(
        cls,
        prices: pd.DataFrame,
        rank: int | None = None,
        k_ar_diff: int = 1,
        deterministic: str = "ci",
        johansen: JohansenResult | None = None,
        confidence: float = 0.95,
    ) -> "VECMModel":
        """Fit a VECM to price levels.

        Parameters
        ----------
        prices:
            ``T×k`` frame of price levels (log prices recommended).
        rank:
            Cointegration rank.  If ``None`` it is estimated with Johansen.
        k_ar_diff:
            Lagged differences in the VECM.
        deterministic:
            statsmodels deterministic spec.  ``"ci"`` = constant inside the
            cointegration relation (a non-zero equilibrium spread level), which
            is what we almost always want for price baskets.
        johansen:
            Pre-computed Johansen result (avoids re-running the test).
        """
        prices = prices.dropna()
        if rank is None:
            johansen = johansen or run_johansen(
                prices, k_ar_diff=k_ar_diff, confidence=confidence
            )
            rank = max(1, johansen.rank)  # trade at least the dominant relation

        res = VECM(
            prices.values, k_ar_diff=k_ar_diff, coint_rank=rank, deterministic=deterministic
        ).fit()

        beta = np.asarray(res.beta)      # k x r
        alpha = np.asarray(res.alpha)    # k x r

        # Normalise the dominant vector on its first leg for interpretability.
        beta = _normalize_beta(beta)

        spread = prices.values @ beta[:, 0]
        return cls(
            names=list(prices.columns),
            beta=beta,
            alpha=alpha,
            rank=int(rank),
            k_ar_diff=k_ar_diff,
            const_spread_mean=float(np.mean(spread)),
            const_spread_std=float(np.std(spread, ddof=1)),
            _statsmodels_res=res,
        )

    # ---- trading accessors ------------------------------------------------
    @property
    def hedge_ratios(self) -> pd.Series:
        """Dominant cointegrating vector as a name->weight series."""
        return pd.Series(self.beta[:, 0], index=self.names, name="hedge_ratio")

    @property
    def speed_of_adjustment(self) -> pd.Series:
        """Dominant α column as a name->loading series."""
        return pd.Series(self.alpha[:, 0], index=self.names, name="alpha")

    def spread(self, prices: pd.DataFrame | pd.Series | np.ndarray, index: int = 0) -> np.ndarray:
        """Project prices onto cointegrating vector ``index`` → the spread series."""
        values = _as_matrix(prices, self.names)
        return values @ self.beta[:, index]

    def zscore(
        self,
        prices: pd.DataFrame | pd.Series | np.ndarray,
        index: int = 0,
        window: int | None = None,
    ) -> np.ndarray:
        """Z-score of the spread.

        With ``window=None`` the in-sample mean/std captured at fit time are
        used (appropriate for a single new observation).  With an integer
        ``window`` a rolling mean/std is applied (for a full series).
        """
        spread = self.spread(prices, index=index)
        spread = np.atleast_1d(spread)
        if window is None:
            std = self.const_spread_std or 1.0
            return (spread - self.const_spread_mean) / std
        s = pd.Series(spread)
        mu = s.rolling(window, min_periods=window).mean()
        sd = s.rolling(window, min_periods=window).std(ddof=1)
        return ((s - mu) / sd).values

    def half_life(self, index: int = 0) -> float:
        """Approximate mean-reversion half-life (in bars) of a spread shock."""
        ab = float(self.alpha[:, index] @ self.beta[:, index])
        rho = 1.0 + ab
        if not (0.0 < rho < 1.0):
            return float("inf")
        return float(-np.log(2.0) / np.log(rho))

    def summary(self) -> str:
        lines = ["VECM model", f"  rank={self.rank}, k_ar_diff={self.k_ar_diff}",
                 "  hedge ratios (beta, dominant vector):"]
        for n, b in self.hedge_ratios.items():
            lines.append(f"    {n:<8} {b:+.4f}")
        lines.append("  speed of adjustment (alpha, dominant vector):")
        for n, a in self.speed_of_adjustment.items():
            lines.append(f"    {n:<8} {a:+.4f}")
        lines.append(f"  spread mean={self.const_spread_mean:.4f} std={self.const_spread_std:.4f}"
                     f"  half-life={self.half_life():.1f} bars")
        return "\n".join(lines)


def _normalize_beta(beta: np.ndarray) -> np.ndarray:
    """Scale each cointegrating vector so its first non-trivial leg is +1."""
    beta = np.asarray(beta, dtype=float).copy()
    for j in range(beta.shape[1]):
        pivot = beta[0, j]
        if abs(pivot) < 1e-12:
            # fall back to the largest-magnitude coefficient
            pivot = beta[np.argmax(np.abs(beta[:, j])), j]
        if abs(pivot) > 1e-12:
            beta[:, j] = beta[:, j] / pivot
    return beta


def _as_matrix(prices, names: list[str]) -> np.ndarray:
    if isinstance(prices, pd.DataFrame):
        return prices[names].values
    if isinstance(prices, pd.Series):
        return prices[names].values.reshape(1, -1)
    arr = np.asarray(prices, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr
