#!/usr/bin/env bash
# Reproduce every Phase 2 simulation number (single core, ~15 min). Deterministic: fixed seeds, no wall-clock inputs
# except the measured policy overhead (policy_us_per_call), which varies slightly by machine.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m unittest discover -s tests
python -m experiments.p2_calibrate        # results/phase2/calibration.json
python -m experiments.p2_tune             # DEV seeds only -> dev_selection.json
python -m experiments.p2_eval             # HELD-OUT seeds, uses dev_selection.json
python -m experiments.p2_analyze          # tables/ and figures/
