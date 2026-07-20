"""Johansen cointegration test wrapper.

The Johansen procedure tests how many independent long-run (cointegrating)
relationships exist inside a basket of ``k`` non-stationary price series.

Intuition (eigenvalue interpretation)
-------------------------------------
The VECM can be written ``ΔY_t = Π Y_{t-1} + Σ Γ_i ΔY_{t-i} + ε_t``.  All the
long-run information lives in the ``k×k`` matrix ``Π``.  The *rank* ``r`` of
``Π`` equals the number of cointegrating relationships:

* ``r = 0``      → ``Π = 0``: no cointegration, every series is an independent
  random walk and there is nothing to trade.
* ``0 < r < k``  → ``Π = α βᵀ`` with ``α, β`` of shape ``k×r``.  There are ``r``
  stationary linear combinations ``βᵀ Y_t`` (the tradeable spreads).
* ``r = k``      → the levels are already stationary (not our regime).

Johansen estimates ``r`` from the ordered eigenvalues ``λ₁ ≥ λ₂ ≥ … ≥ λ_k`` of a
canonical-correlation problem between ``ΔY_t`` and ``Y_{t-1}``.  A large ``λ_i``
means the ``i``-th linear combination is *strongly* mean reverting; ``λ_i ≈ 0``
means that direction behaves like a random walk.  Two likelihood-ratio
statistics turn the eigenvalues into a rank decision:

* **Trace statistic** ``-T Σ_{i=r+1}^{k} ln(1-λ_i)`` tests
  ``H₀: rank ≤ r`` vs ``H₁: rank > r``.
* **Max-eigenvalue statistic** ``-T ln(1-λ_{r+1})`` tests
  ``H₀: rank = r`` vs ``H₁: rank = r+1``.

We walk ``r = 0, 1, …`` and stop at the first ``r`` we cannot reject; that ``r``
is the estimated cointegration rank.  The eigenvectors associated with the
retained eigenvalues are the cointegrating vectors ``β``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import coint_johansen

# Column index into the statsmodels critical-value tables (90%, 95%, 99%).
_CONFIDENCE_COL = {0.90: 0, 0.95: 1, 0.99: 2}


@dataclass
class JohansenResult:
    """Structured output of :func:`run_johansen`.

    Attributes
    ----------
    names:
        Asset names in the same column order as the input frame.
    eigenvalues:
        Ordered eigenvalues ``λ₁ ≥ … ≥ λ_k``.  Larger ⇒ faster mean reversion.
    trace_stat, trace_crit:
        Trace statistics and the chosen-confidence critical values, one entry
        per hypothesised rank ``r = 0 … k-1``.
    max_eig_stat, max_eig_crit:
        Max-eigenvalue statistics and critical values, same indexing.
    eigenvectors:
        ``k×k`` matrix whose *columns* are the cointegrating vectors, ordered by
        eigenvalue.  Column 0 is the dominant (most mean-reverting) relationship.
    rank_trace, rank_max_eig:
        Estimated cointegration rank under each test at ``confidence``.
    confidence:
        Confidence level used for the rank decision (0.90 / 0.95 / 0.99).
    """

    names: list[str]
    eigenvalues: np.ndarray
    trace_stat: np.ndarray
    trace_crit: np.ndarray
    max_eig_stat: np.ndarray
    max_eig_crit: np.ndarray
    eigenvectors: np.ndarray
    rank_trace: int
    rank_max_eig: int
    confidence: float
    det_order: int = 0
    k_ar_diff: int = 1

    @property
    def rank(self) -> int:
        """Conservative rank estimate: the smaller of the two test verdicts.

        Requiring *both* the trace and max-eigenvalue tests to agree guards
        against spuriously trading a weak relationship.
        """
        return int(min(self.rank_trace, self.rank_max_eig))

    def cointegrating_vector(self, index: int = 0, normalize_on: int | str | None = 0) -> np.ndarray:
        """Return one cointegrating vector ``β_index`` (default: the dominant one).

        Parameters
        ----------
        index:
            Which eigenvector (0 = most mean-reverting).
        normalize_on:
            Asset (position or name) whose coefficient is scaled to ``1.0`` so
            the vector reads as a hedge ratio against that leg.  ``None`` leaves
            the raw unit-length eigenvector untouched.
        """
        beta = np.asarray(self.eigenvectors[:, index], dtype=float).copy()
        if normalize_on is not None:
            pos = normalize_on if isinstance(normalize_on, int) else self.names.index(normalize_on)
            pivot = beta[pos]
            if abs(pivot) < 1e-12:
                raise ValueError(
                    f"Cannot normalize on '{self.names[pos]}': coefficient ~0 in this vector."
                )
            beta = beta / pivot
        return beta

    def summary(self) -> str:
        lines = [
            f"Johansen test  (confidence={self.confidence:.0%}, det_order={self.det_order}, "
            f"k_ar_diff={self.k_ar_diff})",
            f"  Assets: {', '.join(self.names)}",
            f"  Estimated rank -> trace: {self.rank_trace}, max-eig: {self.rank_max_eig}, "
            f"consensus: {self.rank}",
            "  r | eigenvalue |  trace  (crit) | max-eig (crit)",
        ]
        for r in range(len(self.eigenvalues)):
            t_flag = "*" if self.trace_stat[r] > self.trace_crit[r] else " "
            m_flag = "*" if self.max_eig_stat[r] > self.max_eig_crit[r] else " "
            lines.append(
                f"  {r} | {self.eigenvalues[r]:10.5f} | "
                f"{self.trace_stat[r]:7.2f} ({self.trace_crit[r]:6.2f}){t_flag} | "
                f"{self.max_eig_stat[r]:7.2f} ({self.max_eig_crit[r]:6.2f}){m_flag}"
            )
        lines.append("  ('*' = reject H0 of rank<=r, i.e. evidence for at least one more vector)")
        return "\n".join(lines)


def _decide_rank(stat: np.ndarray, crit: np.ndarray) -> int:
    """Sequential testing: rank = number of leading hypotheses we can reject.

    We test r=0,1,... and keep going while the statistic exceeds its critical
    value.  The first r we fail to reject is the estimated rank.
    """
    rank = 0
    for r in range(len(stat)):
        if stat[r] > crit[r]:
            rank = r + 1
        else:
            break
    return rank


def run_johansen(
    prices: pd.DataFrame,
    det_order: int = 0,
    k_ar_diff: int = 1,
    confidence: float = 0.95,
) -> JohansenResult:
    """Run the Johansen cointegration test on a frame of price levels.

    Parameters
    ----------
    prices:
        ``T×k`` frame of (log-)price levels, one column per asset.  Use log
        prices when you want the cointegrating vector to read as return hedge
        ratios; the test itself is scale-agnostic.
    det_order:
        Deterministic term inside the cointegration relation:
        ``-1`` none, ``0`` constant (typical for spreads), ``1`` linear trend.
    k_ar_diff:
        Number of lagged differences in the VAR (VECM lag order minus one).
    confidence:
        Confidence level for the rank decision (0.90, 0.95 or 0.99).

    Returns
    -------
    JohansenResult
    """
    if confidence not in _CONFIDENCE_COL:
        raise ValueError(f"confidence must be one of {sorted(_CONFIDENCE_COL)}, got {confidence}")
    prices = prices.dropna()
    k = prices.shape[1]
    if k < 2:
        raise ValueError("Need at least two assets to test for cointegration.")
    if len(prices) < (k_ar_diff + 2) * k + 10:
        raise ValueError(
            f"Not enough observations ({len(prices)}) for k={k}, k_ar_diff={k_ar_diff}."
        )

    res = coint_johansen(prices.values, det_order, k_ar_diff)
    col = _CONFIDENCE_COL[confidence]
    trace_crit = res.cvt[:, col]
    max_crit = res.cvm[:, col]

    return JohansenResult(
        names=list(prices.columns),
        eigenvalues=res.eig,
        trace_stat=res.lr1,
        trace_crit=trace_crit,
        max_eig_stat=res.lr2,
        max_eig_crit=max_crit,
        eigenvectors=res.evec,
        rank_trace=_decide_rank(res.lr1, trace_crit),
        rank_max_eig=_decide_rank(res.lr2, max_crit),
        confidence=confidence,
        det_order=det_order,
        k_ar_diff=k_ar_diff,
    )
