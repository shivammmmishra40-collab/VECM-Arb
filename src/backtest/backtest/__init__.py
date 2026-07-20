"""Microstructure-aware backtester, cost model, and tear sheet."""

from .costs import CostModel, CostParams
from .data import load_prices, DEFAULT_UNIVERSE
from .engine import Backtester, BacktestConfig, BacktestResult
from .tearsheet import (
    performance_stats,
    max_drawdown,
    capacity_analysis,
    generate_tearsheet,
)

__all__ = [
    "CostModel",
    "CostParams",
    "load_prices",
    "DEFAULT_UNIVERSE",
    "Backtester",
    "BacktestConfig",
    "BacktestResult",
    "performance_stats",
    "max_drawdown",
    "capacity_analysis",
    "generate_tearsheet",
]

__version__ = "0.1.0"
