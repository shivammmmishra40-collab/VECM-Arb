#!/usr/bin/env python
"""Convenience wrapper: run the backtest + capacity sweep. See run_demo.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_demo import main  # noqa: E402

if __name__ == "__main__":
    main(["backtest", "--capacity"])
