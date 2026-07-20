"""Dynamic re-hedging when a leg becomes untradeable.

When an asset is halted / illiquid / hard-to-borrow we can no longer hold it,
but the *other* legs are still cointegrated with it.  So instead of dropping the
whole basket we re-solve for market-neutral weights on the surviving ``N-1``
legs that best *replicate the original cointegrating spread*, using CVXPY.

Formulation
-----------
Let ``β`` be the original cointegrating vector over all ``k`` assets and ``ΔY``
the asset (log-)returns with covariance ``Σ``.  The original spread's increment
is ``βᵀ ΔY``.  With a set ``K`` of kept assets and weights ``w`` (zero on removed
legs) the replicated increment is ``wᵀ ΔY_K``.  We minimise the *tracking-error
variance*

    minimize_w   Var( βᵀ ΔY − wᵀ ΔY_K )  =  eᵀ Σ e

where the error vector ``e`` equals ``β_i − w_i`` on kept legs and ``β_i`` on
removed legs (we cannot trade those, so their exposure stays as tracking error).

subject to a **market-neutrality** constraint

    Σ_{i∈K} w_i · b^mkt_i = 0

so the reconstructed book carries ~zero net exposure to the market factor
(``b^mkt`` = each asset's beta to the equal-weight market return, estimated from
the same returns unless supplied).  An optional gross-exposure cap keeps the
solution from levering up to chase the removed leg.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

try:
    import cvxpy as cp
except Exception as _exc:  # pragma: no cover
    cp = None
    _CVXPY_ERR = _exc


@dataclass
class HedgeResult:
    weights: dict                    # kept-asset -> weight
    excluded: list                   # removed assets
    tracking_error: float            # std of the tracking difference (per-bar)
    net_market_beta: float           # residual market exposure of the new book
    original_net_beta: float         # market exposure of the original spread
    status: str = "optimal"

    def as_full_vector(self, names: list[str]) -> np.ndarray:
        return np.array([self.weights.get(n, 0.0) for n in names], dtype=float)


class Hedger:
    """Convex re-hedger operating over a fixed return covariance."""

    def __init__(
        self,
        returns: pd.DataFrame,
        market_beta: "pd.Series | None" = None,
        gross_limit: "float | None" = None,
        ridge: float = 1e-8,
    ):
        if cp is None:  # pragma: no cover
            raise ImportError(f"cvxpy is required for the Hedger: {_CVXPY_ERR}")
        self.returns = returns.dropna()
        self.names = list(self.returns.columns)
        cov = np.cov(self.returns.values, rowvar=False)
        cov = (cov + cov.T) / 2.0 + ridge * np.eye(cov.shape[0])
        self.cov = cov
        self.market_beta = (
            market_beta if market_beta is not None else self._estimate_market_beta()
        )
        self.gross_limit = gross_limit

    def _estimate_market_beta(self) -> pd.Series:
        """Beta of each asset to the equal-weight market return."""
        mkt = self.returns.mean(axis=1)
        var_m = float(mkt.var(ddof=1)) or 1e-12
        betas = {a: float(self.returns[a].cov(mkt) / var_m) for a in self.names}
        return pd.Series(betas, name="market_beta")

    def reweight(self, model, keep: list[str], neutral: bool = True) -> HedgeResult:
        """Recompute market-neutral weights over ``keep`` tracking model's spread.

        Parameters
        ----------
        model:
            The fitted :class:`~vecm.VECMModel` (supplies ``β`` and asset order).
        keep:
            Assets we are still allowed to trade.
        neutral:
            Enforce the market-neutrality equality constraint.
        """
        names = list(model.names)
        beta = np.asarray(model.beta[:, 0], dtype=float)
        # align covariance / market beta to the model's asset order
        cov = self._aligned_cov(names)
        b_mkt = np.array([float(self.market_beta.get(n, 0.0)) for n in names])

        keep_idx = [names.index(a) for a in keep]
        keep_mask = np.zeros(len(names), dtype=bool)
        keep_mask[keep_idx] = True

        w = cp.Variable(len(keep))
        # full-length error vector e: kept -> beta - w ; removed -> beta
        e = np.array(beta, dtype=object)  # placeholder; build expression per leg
        expr_terms = []
        w_full = []
        j = 0
        for i in range(len(names)):
            if keep_mask[i]:
                w_full.append(w[j])
                expr_terms.append(beta[i] - w[j])
                j += 1
            else:
                w_full.append(0.0)
                expr_terms.append(beta[i])
        err = cp.hstack(expr_terms)

        objective = cp.Minimize(cp.quad_form(err, cp.psd_wrap(cov)))
        constraints = []
        if neutral:
            b_keep = b_mkt[keep_idx]
            constraints.append(b_keep @ w == 0)
        if self.gross_limit is not None:
            constraints.append(cp.norm1(w) <= self.gross_limit)

        prob = cp.Problem(objective, constraints)
        prob.solve()

        if w.value is None:
            raise RuntimeError(f"hedge optimization failed: status={prob.status}")

        weights = {a: float(v) for a, v in zip(keep, w.value)}
        w_vec = np.array([weights.get(n, 0.0) for n in names])

        # residual tracking error (per-bar std)
        e_val = beta - w_vec
        te_var = float(e_val @ cov @ e_val)
        te = float(np.sqrt(max(te_var, 0.0)))

        return HedgeResult(
            weights=weights,
            excluded=[a for a in names if a not in keep],
            tracking_error=te,
            net_market_beta=float(w_vec @ b_mkt),
            original_net_beta=float(beta @ b_mkt),
            status=prob.status,
        )

    def _aligned_cov(self, names: list[str]) -> np.ndarray:
        idx = [self.names.index(n) for n in names]
        return self.cov[np.ix_(idx, idx)]
