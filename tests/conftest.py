"""Pytest bootstrap: put the four src modules on the path (no install needed)."""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _m in ("vecm", "pipeline", "risk", "backtest"):
    p = os.path.join(_ROOT, "src", _m)
    if p not in sys.path:
        sys.path.insert(0, p)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault("VECMARB_OFFLINE", "1")  # tests never hit the network
