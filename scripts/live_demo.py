#!/usr/bin/env python
"""Convenience wrapper: Binance live crypto demo. See run_demo.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_demo import main  # noqa: E402

if __name__ == "__main__":
    main(["live"] + sys.argv[1:])
