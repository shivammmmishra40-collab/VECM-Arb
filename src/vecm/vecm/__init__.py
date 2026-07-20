"""VECM-ARB econometrics core: Johansen test, VECM, rolling breakdown monitor."""

from .johansen import JohansenResult, run_johansen
from .model import VECMModel
from .monitor import BreakdownEvent, CointegrationMonitor
from .selection import SubsetSelection, select_cointegrated_subset
from .synthetic import SyntheticSystem, generate_cointegrated_system

__all__ = [
    "JohansenResult",
    "run_johansen",
    "VECMModel",
    "BreakdownEvent",
    "CointegrationMonitor",
    "SubsetSelection",
    "select_cointegrated_subset",
    "SyntheticSystem",
    "generate_cointegrated_system",
]

__version__ = "0.1.0"
