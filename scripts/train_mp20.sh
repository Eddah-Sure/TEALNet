#!/usr/bin/env bash
# Reproduce the MP-20 run of the paper (100 epochs, seed 0, batch 32; ~1.5 h on a T4).
set -euo pipefail
DATA=${1:-data/MP20}
teal train --data-root "$DATA" --out-dir runs/mp20 --epochs 100 --seed 0 "${@:2}"
