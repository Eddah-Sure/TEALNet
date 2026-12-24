#!/usr/bin/env bash
# Component ablations (not run in the paper). Each switch removes one ingredient.
set -euo pipefail
DATA=${1:-data/MP20}
for abl in "--no-angles" "--no-edge-update" "--no-atom-readout" "--lattice raw" "--label-drop 0 --wyck-drop 0" "--arch v2"; do
  name=$(echo "$abl" | tr -d '-' | tr ' ' '_')
  teal train --data-root "$DATA" --out-dir "runs/ablation_${name}" --epochs 100 --seed 0 $abl
done
