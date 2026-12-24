#!/usr/bin/env bash
# Reproduce the MPTS-52 run of the paper (150 epochs, seed 0, batch 32; ~3.9 h on a T4).
# Interrupted runs (e.g. on Colab) can be continued by re-running with --resume.
set -euo pipefail
DATA=${1:-data/MPTS52}
teal train --data-root "$DATA" --out-dir runs/mpts52 --epochs 150 --seed 0 "${@:2}"
