"""Price-data loading with a local CSV cache.

Default universe is the sector-ETF basket from the brief (XLF, XLE, XLK, XLI,
XLV, XLY); everything is configurable.  Downloads adjusted daily closes via
yfinance and caches them under ``data/`` so backtests are reproducible and don't
hammer the network.  A synthetic fallback keeps CI green with no internet.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_UNIVERSE = ["XLF", "XLE", "XLK", "XLI", "XLV", "XLY"]


def _cache_path(cache_dir: str, tickers, start, end) -> Path:
    key = "-".join(tickers) + f"_{start}_{end}.csv"
    return Path(cache_dir) / key


def load_prices(
    tickers: "list[str] | None" = None,
    start: str = "2015-01-01",
    end: str = "2024-12-31",
    cache_dir: str = "data",
    use_cache: bool = True,
    log: bool = True,
) -> pd.DataFrame:
    """Load adjusted daily closes for ``tickers`` as a (log-)price frame.

    Returns a ``T×k`` frame indexed by date.  On network failure (or when
    ``VECMARB_OFFLINE=1``) falls back to a deterministic synthetic basket so the
    pipeline always has data to chew on.
    """
    tickers = tickers or DEFAULT_UNIVERSE
    os.makedirs(cache_dir, exist_ok=True)
    path = _cache_path(cache_dir, tickers, start, end)

    if use_cache and path.exists():
        px = pd.read_csv(path, index_col=0, parse_dates=True)
    else:
        px = _download(tickers, start, end)
        if px is not None and not px.empty:
            px.to_csv(path)
    if px is None or px.empty:
        px = _synthetic_fallback(tickers, start, end)

    px = px[tickers].dropna(how="all").ffill().dropna()
    return np.log(px) if log else px


def _download(tickers, start, end):
    if os.environ.get("VECMARB_OFFLINE") == "1":
        return None
    try:
        import yfinance as yf
        raw = yf.download(
            tickers, start=start, end=end, auto_adjust=True,
            progress=False, group_by="column",
        )
        if raw is None or len(raw) == 0:
            return None
        # yfinance returns a column MultiIndex (field, ticker) for multi-download
        if isinstance(raw.columns, pd.MultiIndex):
            close = raw["Close"] if "Close" in raw.columns.get_level_values(0) else raw
        else:
            close = raw[["Close"]].rename(columns={"Close": tickers[0]})
        close = close.dropna(how="all")
        return close
    except Exception:
        return None


def _synthetic_fallback(tickers, start, end):
    """Cointegrated synthetic basket so offline runs still work end-to-end."""
    from vecm import generate_cointegrated_system

    n = len(pd.bdate_range(start, end))
    k = len(tickers)
    beta = [1.0] + list(-0.5 - 0.1 * np.arange(k - 1))
    sysd = generate_cointegrated_system(beta=beta, n=n, seed=42, names=tickers)
    # generate_cointegrated_system returns log-price-like levels; exponentiate to
    # give price levels, so downstream log() is consistent with the real path.
    prices = np.exp(sysd.prices)
    prices.index = pd.bdate_range(start, periods=n)
    return prices
