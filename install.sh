#!/usr/bin/env bash
# Install the four VECM-ARB modules as editable packages with clean interfaces.
# Usage:  bash install.sh   (or: pip install -r requirements.txt to skip editable installs)
set -euo pipefail
PYTHON="${PYTHON:-python}"

echo ">> upgrading pip"
"$PYTHON" -m pip install --upgrade pip >/dev/null

echo ">> installing shared dependencies"
"$PYTHON" -m pip install -r requirements.txt

echo ">> installing the four modules (editable)"
# --no-deps: the shared deps are already installed above, and the inter-module
# deps (vecm-arb-core, ...) are local packages not published to PyPI.
"$PYTHON" -m pip install --no-deps -e src/vecm -e src/risk -e src/pipeline -e src/backtest

echo ">> done. Try:  $PYTHON run_demo.py johansen"
