#!/usr/bin/env bash
# Generate the A/B experiment and run the Bayesian analysis.
set -e
cd "$(dirname "$0")"

pip install -r requirements.txt
python3 src/generate_data.py
python3 src/bayesian.py
echo ""
echo "See reports/posteriors.png and reports/metrics.json"
