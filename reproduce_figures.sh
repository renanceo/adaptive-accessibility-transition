#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python3}"

"$PYTHON_BIN" src/build_figure1_transition.py
"$PYTHON_BIN" src/build_figure2_accessibility.py
"$PYTHON_BIN" src/build_figure3_memory.py
"$PYTHON_BIN" src/build_figure4_robustness.py
"$PYTHON_BIN" src/build_figure5_legitimacy.py
