"""Microstructure-aware VECM spread backtester.

Trades the mean reversion of the VECM cointegrating spread:

* **Signal** — rolling z-score of ``βᵀ log(P_t)``.  Enter when the spread is
  stretched (``|z| ≥ entry_z``), exit near the mean (``|z| ≤ exit_z``), hard-stop
  on a blow-out (``|z| ≥ stop_z``).  Long-spread means long the ``+β`` legs and
  short the ``−β`` legs, sized to a target gross notional.
* **Costs** — every rebalance pays maker/taker fees and square-root market
  impact; short legs accrue borrow daily (see :mod:`backtest.costs`).
* **Cointegration Breakdown Protocol** — a rolling :class:`CointegrationMonitor`
  re-tests the basket each bar.  On a :class:`BreakdownEvent` the book is
  liquidated to flat automatically, the event is logged, and trading stays
  suspended until cointegration is re-established.

The same engine, run across a grid of ``capital`` values, powers the capacity
analysis: order size scales with AUM, impact scales with ``sqrt(size/ADV)``, and
net alpha decays — quantifying the strategy's capacity.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from vecm import VECMModel, CointegrationMonitor, BreakdownEvent

from .costs import CostModel

log = logging.getLogger("backtest.engine")


@dataclass
class BacktestConfig:
    entry_z: float = 2.0
    exit_z: float = 0.5
    stop_z: float = 4.0
    zscore_window: int = 60
    train_window: int = 252
    capital: float = 1_000_000.0
    gross_leverage: float = 1.0
    borrow: bool = True
    rank: "int | None" = None
    k_ar_diff: int = 1
    det_order: int = 1              # 1 = linear trend inside cointegration relation
    use_monitor: bool = True
    monitor_window: int = 252
    required_rank: int = 1
    recheck_every: int = 5
    persistence: int = 3
    sigma_window: int = 60


@dataclass
class BacktestResult:
    equity: pd.Series
    returns: pd.Series
    positions: pd.DataFrame
    zscore: pd.Series
    spread: pd.Series
    fee_cost: pd.Series
    impact_cost: pd.Series
    borrow_cost: pd.Series
    breakdown_events: list
    model: VECMModel
    config: BacktestConfig
    capital: float

    @property
    def total_cost(self) -> pd.Series:
        return self.fee_cost + self.impact_cost + self.borrow_cost


class Backtester:
    """Event-loop backtester over a frame of log-prices."""

    def __init__(
        self,
        log_prices: pd.DataFrame,
        cost_model: CostModel,
        config: BacktestConfig | None = None,
        model: VECMModel | None = None,
        adv: "dict | float" = 5e7,
        htb_assets: "set | None" = None,
    ):
        self.logp = log_prices.dropna()
        self.levels = np.exp(self.logp)
        self.cost_model = cost_model
        self.config = config or BacktestConfig()
        self.model = model
        self.adv = adv
        self.htb_assets = htb_assets or set()
        self.assets = list(self.logp.columns)

    def _adv_for(self, asset: str) -> float:
        return self.adv[asset] if isinstance(self.adv, dict) else float(self.adv)

    def run(self) -> BacktestResult:
        cfg = self.config
        logp = self.logp
        levels = self.levels
        idx = logp.index
        n = len(logp)
        assets = self.assets

        if n <= cfg.train_window + cfg.zscore_window:
            raise ValueError(
                f"Not enough data ({n} bars) for train_window={cfg.train_window} "
                f"+ zscore_window={cfg.zscore_window}."
            )

        # --- fit model on the training window (walk-forward, no look-ahead) ---
        train = logp.iloc[: cfg.train_window]
        deterministic = "cili" if cfg.det_order == 1 else "ci"
        if self.model is None:
            self.model = VECMModel.fit(
                train, rank=cfg.rank, k_ar_diff=cfg.k_ar_diff, deterministic=deterministic
            )
        model = self.model
        beta = model.beta[:, 0]
        beta_map = dict(zip(model.names, beta))
        beta_vec = np.array([beta_map[a] for a in assets])
        gross_beta = float(np.sum(np.abs(beta_vec))) or 1.0

        # --- rolling spread / z-score (computed on full series, used causally) ---
        spread = pd.Series(logp.values @ beta_vec, index=idx, name="spread")
        roll_mean = spread.rolling(cfg.zscore_window, min_periods=cfg.zscore_window).mean()
        roll_std = spread.rolling(cfg.zscore_window, min_periods=cfg.zscore_window).std(ddof=1)
        zscore = ((spread - roll_mean) / roll_std).rename("zscore")

        # rolling per-asset daily vol for the impact model
        logret = logp.diff()
        sigma = logret.rolling(cfg.sigma_window, min_periods=10).std(ddof=1).bfill()

        # --- cointegration monitor ---
        monitor = None
        if cfg.use_monitor:
            events = []
            monitor = CointegrationMonitor(
                window=cfg.monitor_window,
                required_rank=cfg.required_rank,
                recheck_every=cfg.recheck_every,
                persistence=cfg.persistence,
                k_ar_diff=cfg.k_ar_diff,
                det_order=cfg.det_order,
                on_breakdown=events.append,
            )
            monitor.prime(train)
        else:
            events = []

        target_gross = cfg.capital * cfg.gross_leverage
        scale = target_gross / gross_beta

        # state
        u = 0                       # current spread unit: +1 long, -1 short, 0 flat
        prev_shares = np.zeros(len(assets))
        equity = cfg.capital
        eq_curve, ret_curve = [], []
        fee_s, impact_s, borrow_s = [], [], []
        pos_records = []

        start = cfg.train_window
        for t in range(start, n):
            px_t = levels.iloc[t].values
            px_prev = levels.iloc[t - 1].values

            # 1) mark-to-market PnL of yesterday's book over [t-1, t]
            pnl = float(np.dot(prev_shares, px_t - px_prev))

            # 2) cointegration health check (causal: uses data up to t)
            if monitor is not None:
                ev = monitor.update(idx[t], logp.iloc[t])
                if isinstance(ev, BreakdownEvent):
                    log.info("Breakdown protocol: %s", ev)

            broken = bool(monitor.broken) if monitor is not None else False

            # 3) decide target spread unit
            z = zscore.iloc[t]
            if broken:
                u = 0                                   # liquidate & stay flat
            elif not np.isnan(z):
                if u == 0:
                    if z >= cfg.entry_z:
                        u = -1
                    elif z <= -cfg.entry_z:
                        u = +1
                else:
                    if abs(z) <= cfg.exit_z or abs(z) >= cfg.stop_z:
                        u = 0

            # 4) translate to target shares
            target_notional = u * beta_vec * scale
            target_shares = target_notional / px_t

            # 5) transaction costs on the rebalance trade
            trade = target_shares - prev_shares
            fee_c = impact_c = 0.0
            for i, a in enumerate(assets):
                if trade[i] == 0.0:
                    continue
                notional = trade[i] * px_t[i]
                fee_c += self.cost_model.fee_cost(a, notional)
                impact_c += self.cost_model.impact_cost(
                    a, trade[i], self._adv_for(a), float(sigma.iloc[t, i]), px_t[i]
                )

            # 6) daily borrow on short legs held into next day
            borrow_c = 0.0
            if cfg.borrow:
                for i, a in enumerate(assets):
                    notional_i = target_shares[i] * px_t[i]
                    if notional_i < 0:
                        borrow_c += self.cost_model.borrow_cost(
                            a, notional_i, days=1.0,
                            hard_to_borrow=(a in self.htb_assets),
                        )

            costs = fee_c + impact_c + borrow_c
            equity += pnl - costs
            ret_curve.append((pnl - costs) / cfg.capital)
            eq_curve.append(equity)
            fee_s.append(fee_c)
            impact_s.append(impact_c)
            borrow_s.append(borrow_c)
            pos_records.append(target_shares.copy())
            prev_shares = target_shares

        out_idx = idx[start:]
        positions = pd.DataFrame(pos_records, index=out_idx, columns=assets)
        return BacktestResult(
            equity=pd.Series(eq_curve, index=out_idx, name="equity"),
            returns=pd.Series(ret_curve, index=out_idx, name="returns"),
            positions=positions,
            zscore=zscore.loc[out_idx],
            spread=spread.loc[out_idx],
            fee_cost=pd.Series(fee_s, index=out_idx, name="fee"),
            impact_cost=pd.Series(impact_s, index=out_idx, name="impact"),
            borrow_cost=pd.Series(borrow_s, index=out_idx, name="borrow"),
            breakdown_events=events,
            model=model,
            config=cfg,
            capital=cfg.capital,
        )
