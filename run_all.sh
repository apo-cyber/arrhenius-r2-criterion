#!/usr/bin/env bash
# Reproduce every table and figure of the paper. About one minute on a laptop.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
mkdir -p output figures
$PY r2_width.py            > output/r2_width.txt            # Table 1, Figure 1, residual-vs-SE
$PY r2_arrhenius_sweep.py  > output/r2_arrhenius_sweep.txt  # design-space sweep; Section 4.1-4.3
$PY robustness_checks.py   > output/robustness_checks.txt   # Table S1; anchors, Ea, n, thresholds, LOF-F, kinetic order, seeds
$PY r2_break.py            > output/r2_break.txt            # Table 4
$PY assumption_checks.py   > output/assumption_checks.txt   # Tables S2-S5, coverage of the lower bound, test scale
$PY realtime_power.py      > output/realtime_power.txt      # Tables 2 and 3, Section 4.5
PAPERB_FIG_DIR=figures $PY make_figures.py                  # Figures 1, 2, S1 as PNG/PDF/TIFF
echo "done: output/*.txt, figures/*"
