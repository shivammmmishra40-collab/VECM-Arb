"""Performance tear sheet + capacity analysis.

* :func:`performance_stats` — Sharpe, Sortino, max drawdown, CAGR, hit-rate.
* :func:`capacity_analysis` — re-runs the backtest across an AUM grid
  ($1M → $500M by default) and reports where square-root market impact eats the
  alpha.  Because impact ∝ sqrt(order_size/ADV) while gross PnL ∝ AUM, the *net*
  return per dollar decays like ``a − b·sqrt(AUM)`` and eventually goes negative;
  that crossover is the strategy's capacity.
* :func:`generate_tearsheet` — renders a multi-panel PNG (equity, drawdown,
  z-score, cost decomposition, capacity curve).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def max_drawdown(equity: pd.Series) -> float:
    """Largest peak-to-trough decline of the equity curve (fraction, ≤ 0)."""
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(drawdown.min())


def performance_stats(returns: pd.Series, equity: pd.Series | None = None) -> dict:
    """Standard performance statistics from a per-bar return series."""
    r = returns.dropna()
    if equity is None:
        equity = (1.0 + r).cumprod()
    ann_factor = np.sqrt(TRADING_DAYS)
    mean = r.mean()
    std = r.std(ddof=1)
    downside = r[r < 0].std(ddof=1)
    sharpe = float(mean / std * ann_factor) if std > 0 else 0.0
    sortino = float(mean / downside * ann_factor) if downside and downside > 0 else 0.0
    n_years = len(r) / TRADING_DAYS
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0) if len(equity) else 0.0
    cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (1 / n_years) - 1.0) if n_years > 0 else 0.0
    return {
        "sharpe": sharpe,
        "sortino": sortino,
        "ann_return": float(mean * TRADING_DAYS),
        "ann_vol": float(std * ann_factor),
        "cagr": cagr,
        "total_return": total_return,
        "max_drawdown": max_drawdown(equity) if len(equity) else 0.0,
        "hit_rate": float((r > 0).mean()),
        "n_bars": int(len(r)),
    }


@dataclass
class CapacityPoint:
    aum: float
    sharpe: float
    ann_return: float
    ann_impact_bps: float       # mean daily impact cost in bps of AUM, annualised
    max_drawdown: float


def capacity_analysis(
    log_prices: pd.DataFrame,
    cost_model,
    base_config,
    aum_grid=None,
    adv: "dict | float" = 5e7,
    htb_assets=None,
    model=None,
):
    """Sweep AUM and measure how net performance degrades with size.

    Returns ``(DataFrame, capacity_aum)`` where ``capacity_aum`` is the AUM at
    which net annualised return first turns non-positive (``inf`` if it never
    does within the grid).
    """
    from dataclasses import replace

    from .engine import Backtester

    if aum_grid is None:
        aum_grid = np.geomspace(1e6, 5e8, 16)

    rows = []
    for aum in aum_grid:
        cfg = replace(base_config, capital=float(aum))
        bt = Backtester(
            log_prices, cost_model, cfg, model=model, adv=adv, htb_assets=htb_assets
        )
        res = bt.run()
        stats = performance_stats(res.returns, res.equity)
        ann_impact_bps = float(res.impact_cost.mean() / aum * TRADING_DAYS * 1e4)
        rows.append(
            CapacityPoint(
                aum=float(aum),
                sharpe=stats["sharpe"],
                ann_return=stats["ann_return"],
                ann_impact_bps=ann_impact_bps,
                max_drawdown=stats["max_drawdown"],
            )
        )

    df = pd.DataFrame([r.__dict__ for r in rows]).set_index("aum")
    below = df[df["ann_return"] <= 0]
    capacity_aum = float(below.index[0]) if len(below) else float("inf")
    return df, capacity_aum


def generate_tearsheet(result, capacity_df=None, out_path="docs/tearsheet.png",
                       title="VECM-ARB Performance Tear Sheet"):
    """Render a multi-panel tear sheet PNG.  Returns the stats dict."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stats = performance_stats(result.returns, result.equity)
    n_panels = 5 if capacity_df is not None else 4
    fig, axes = plt.subplots(n_panels, 1, figsize=(11, 2.4 * n_panels))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    ax = axes[0]
    ax.plot(result.equity.index, result.equity.values, color="#1f77b4")
    ax.set_title(
        f"Equity  |  Sharpe {stats['sharpe']:.2f}  MaxDD {stats['max_drawdown']:.1%}  "
        f"AnnRet {stats['ann_return']:.1%}  HitRate {stats['hit_rate']:.1%}"
    )
    ax.set_ylabel("Equity ($)")

    ax = axes[1]
    dd = result.equity / result.equity.cummax() - 1.0
    ax.fill_between(dd.index, dd.values, 0, color="#d62728", alpha=0.5)
    ax.set_title("Drawdown")
    ax.set_ylabel("Drawdown")

    ax = axes[2]
    ax.plot(result.zscore.index, result.zscore.values, color="#2ca02c", lw=0.8)
    ax.axhline(result.config.entry_z, color="grey", ls="--", lw=0.7)
    ax.axhline(-result.config.entry_z, color="grey", ls="--", lw=0.7)
    ax.axhline(0, color="black", lw=0.5)
    for ev in result.breakdown_events:
        ax.axvline(ev.timestamp, color="red", ls=":", lw=1.0)
    ax.set_title(f"Spread z-score (entry ±{result.config.entry_z}, "
                 f"{len(result.breakdown_events)} breakdown events)")
    ax.set_ylabel("z")

    ax = axes[3]
    cum_fee = result.fee_cost.cumsum()
    cum_impact = result.impact_cost.cumsum()
    cum_borrow = result.borrow_cost.cumsum()
    ax.plot(cum_fee.index, cum_fee.values, label="fees")
    ax.plot(cum_impact.index, cum_impact.values, label="impact")
    ax.plot(cum_borrow.index, cum_borrow.values, label="borrow")
    ax.set_title("Cumulative costs ($)")
    ax.legend(loc="upper left", fontsize=8)

    if capacity_df is not None:
        ax = axes[4]
        ax.plot(capacity_df.index / 1e6, capacity_df["sharpe"], marker="o", color="#9467bd")
        ax.set_xscale("log")
        ax.set_xlabel("AUM ($M, log scale)")
        ax.set_ylabel("Net Sharpe")
        ax.axhline(0, color="black", lw=0.5)
        ax.set_title("Capacity: net Sharpe vs AUM")
        ax2 = ax.twinx()
        ax2.plot(capacity_df.index / 1e6, capacity_df["ann_return"] * 100,
                 marker="s", color="#ff7f0e", alpha=0.6, label="ann return %")
        ax2.set_ylabel("Ann return (%)", color="#ff7f0e")
        ax2.axhline(0, color="#ff7f0e", ls=":", lw=0.7)

    import os
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return stats
