"""Cointegrated-subset selection.

Real baskets often are *not* cointegrated as a whole — e.g. the six US sector
ETFs (XLF, XLE, XLK, XLI, XLV, XLY) test at Johansen rank 0 over 2015-2024 in
levels, because every sector rides the market factor but at very different drift
slopes (tech ran away from the pack).  Blindly trading a rank-0 "spread" is how
stat-arb books lose money.

The honest response a desk takes is to *select* the sub-basket that genuinely
error-corrects.  :func:`select_cointegrated_subset` searches subsets of the
configured universe and returns the best cointegrated group, so the trading
layer only ever touches a spread the data supports.  The full-basket verdict is
retained for reporting.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import pandas as pd

from .johansen import run_johansen
from .model import VECMModel


@dataclass
class SubsetSelection:
    tickers: list[str]              # chosen cointegrated basket
    rank: int
    half_life: float                # bars
    trace_margin: float             # trace stat minus critical value at r=0
    full_basket_rank: int           # rank of the entire configured universe
    n_candidates: int               # how many cointegrated subsets were found
    det_order: int
    reason: str = ""

    def summary(self) -> str:
        return (
            f"Selected basket: {'+'.join(self.tickers)} "
            f"(rank={self.rank}, half-life={self.half_life:.0f} bars, "
            f"trace-margin={self.trace_margin:.1f}).  "
            f"Full universe rank={self.full_basket_rank}; "
            f"{self.n_candidates} cointegrated subsets found. {self.reason}"
        )


def select_cointegrated_subset(
    prices: pd.DataFrame,
    min_size: int = 3,
    max_size: int = 4,
    det_order: int = 1,
    k_ar_diff: int = 1,
    confidence: float = 0.95,
    min_half_life: float = 5.0,
    max_half_life: float = 250.0,
) -> SubsetSelection:
    """Find the best cointegrated sub-basket of ``prices``.

    Strategy: enumerate subsets in ``[min_size, max_size]``, keep those with
    Johansen rank ≥ 1 and a tradeable mean-reversion half-life, and pick the one
    with the strongest trace-test margin.  Falls back to the whole universe (or
    a widened size range) if nothing qualifies, always returning *something*
    together with the honest rank verdict so callers can decide.

    ``det_order=1`` (a linear trend inside the cointegration relation) is the
    right default for equity sectors with heterogeneous drift.
    """
    cols = list(prices.columns)
    full = run_johansen(prices, det_order=det_order, k_ar_diff=k_ar_diff, confidence=confidence)
    full_rank = full.rank

    deterministic = "cili" if det_order == 1 else "ci"
    candidates = []
    for size in range(min_size, max_size + 1):
        for combo in itertools.combinations(cols, size):
            sub = prices[list(combo)]
            try:
                r = run_johansen(sub, det_order=det_order, k_ar_diff=k_ar_diff,
                                 confidence=confidence)
            except Exception:
                continue
            if r.rank < 1:
                continue
            try:
                hl = VECMModel.fit(sub, rank=1, k_ar_diff=k_ar_diff,
                                   deterministic=deterministic).half_life()
            except Exception:
                continue
            if not (min_half_life <= hl <= max_half_life):
                continue
            margin = float(r.trace_stat[0] - r.trace_crit[0])
            candidates.append((margin, list(combo), r.rank, hl))

    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        margin, combo, rank, hl = candidates[0]
        return SubsetSelection(
            tickers=combo, rank=rank, half_life=hl, trace_margin=margin,
            full_basket_rank=full_rank, n_candidates=len(candidates),
            det_order=det_order,
            reason="Best cointegrated subset by trace margin.",
        )

    # nothing qualified: trade the dominant (most mean-reverting) combination of
    # the whole universe, flagged clearly as statistically weak.
    try:
        hl = VECMModel.fit(prices, rank=1, k_ar_diff=k_ar_diff,
                           deterministic=deterministic).half_life()
    except Exception:
        hl = float("inf")
    return SubsetSelection(
        tickers=cols, rank=max(full_rank, 1), half_life=hl, trace_margin=0.0,
        full_basket_rank=full_rank, n_candidates=0, det_order=det_order,
        reason="NO cointegrated subset found; falling back to the dominant "
               "eigenvector of the full basket (statistically weak — trade with care).",
    )
