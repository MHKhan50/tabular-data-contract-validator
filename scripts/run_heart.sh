#!/bin/bash
# Run both experiments on the UCI Heart Disease data (downloaded and cached on first use). About a minute on a laptop.
set -e
cd "$(dirname "$0")/.."
python3 -m pip install --user -q numpy pandas scikit-learn scipy pytest 2>/dev/null || true
PYTHONPATH=src python3 -m pytest -q
PYTHONPATH=src python3 -W ignore -m tabcontract.cli --out results --repeats 50
