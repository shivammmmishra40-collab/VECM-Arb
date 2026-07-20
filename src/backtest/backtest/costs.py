"""Microstructure cost model: fees, short borrow, square-root market impact.

Three cost channels, all parameterised from ``config.yaml``:

1. **Maker/taker fees** — bps on traded notional.  Crossing the spread pays the
   taker fee; resting pays (or earns) the maker fee.  We assume taker fills for
   conservatism unless told otherwise.

2. **Short borrow** — an annualised financing rate (bps/yr) charged daily on the
   *short* notional you carry.  Hard-to-borrow names get a punitive rate.

3. **Square-root market impact** — the dominant cost at size.  Following the
   Almgren/BARRA form,

        impact_fraction = eta · σ · sqrt( Q / ADV )

   where ``σ`` is the asset's daily return volatility, ``Q`` the traded shares
   (or notional) and ``ADV`` the average daily volume in the same units.  Impact
   grows with the *square root* of participation, which is exactly what makes a
   strategy's alpha evaporate as AUM (hence order size) rises — the mechanism
   the capacity analysis quantifies.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class CostParams:
    """Per-asset (or default) cost parameters."""

    taker_fee_bps: float = 1.0          # bps of notional to cross
    maker_fee_bps: float = -0.2         # negative = rebate
    borrow_bps_yr: float = 50.0         # annualised short borrow, bps
    htb_borrow_bps_yr: float = 500.0    # hard-to-borrow penalty rate, bps
    impact_eta: float = 0.5             # square-root impact coefficient
    trading_days: int = 252


@dataclass
class CostModel:
    """Applies the three cost channels given prices, ADV and volatility."""

    default: CostParams = field(default_factory=CostParams)
    per_asset: dict = field(default_factory=dict)   # asset -> CostParams
    taker: bool = True                              # cross the spread?

    def params(self, asset: str) -> CostParams:
        return self.per_asset.get(asset, self.default)

    # ---- individual channels ---------------------------------------------
    def fee_cost(self, asset: str, traded_notional: float) -> float:
        p = self.params(asset)
        bps = p.taker_fee_bps if self.taker else p.maker_fee_bps
        return abs(traded_notional) * bps * 1e-4

    def impact_cost(
        self, asset: str, traded_shares: float, adv_shares: float,
        sigma_daily: float, price: float,
    ) -> float:
        """Square-root impact in currency units.

        ``impact_fraction = eta·σ·sqrt(Q/ADV)``; cost = fraction · traded notional.
        """
        p = self.params(asset)
        if adv_shares <= 0 or traded_shares == 0:
            return 0.0
        participation = abs(traded_shares) / adv_shares
        frac = p.impact_eta * sigma_daily * np.sqrt(participation)
        return frac * abs(traded_shares) * price

    def borrow_cost(
        self, asset: str, short_notional: float, days: float = 1.0,
        hard_to_borrow: bool = False,
    ) -> float:
        """Daily borrow accrual on a short position (``short_notional`` >= 0)."""
        p = self.params(asset)
        rate = p.htb_borrow_bps_yr if hard_to_borrow else p.borrow_bps_yr
        return abs(short_notional) * (rate * 1e-4) * (days / p.trading_days)

    # ---- convenience ------------------------------------------------------
    def turnover_cost(
        self, asset: str, traded_shares: float, price: float,
        adv_shares: float, sigma_daily: float,
    ) -> float:
        """Total *transaction* cost (fee + impact) for one rebalance trade."""
        notional = traded_shares * price
        return self.fee_cost(asset, notional) + self.impact_cost(
            asset, traded_shares, adv_shares, sigma_daily, price
        )

    @classmethod
    def from_config(cls, cfg: dict) -> "CostModel":
        """Build from the ``costs`` section of ``config.yaml``."""
        cfg = cfg or {}
        d = cfg.get("default", {})
        default = CostParams(**{k: d[k] for k in d if k in CostParams.__dataclass_fields__})
        per = {}
        for asset, ap in (cfg.get("per_asset") or {}).items():
            merged = {**default.__dict__, **ap}
            per[asset] = CostParams(
                **{k: merged[k] for k in merged if k in CostParams.__dataclass_fields__}
            )
        return cls(default=default, per_asset=per, taker=cfg.get("taker", True))
