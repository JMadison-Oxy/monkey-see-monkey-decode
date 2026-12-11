#!/usr/bin/env bash
# Run every analysis in order and regenerate all results and figures.
# Usage: ./run_all.sh [path/to/Freiwald_Tsao_faceviews_AM_data_csv]
set -euo pipefail
DATA="${1:-data/Freiwald_Tsao_faceviews_AM_data_csv}"
OUT="results"

python3 load_data.py         --data "$DATA" --out "$OUT"   # build caches (about 1 minute)
python3 within_monkey.py     --data "$DATA" --out "$OUT"   # Stage 1
python3 cross_monkey_svm.py  --data "$DATA" --out "$OUT"   # Stage 3 + 59-neuron bootstrap
python3 strict_transfer.py   --data "$DATA" --out "$OUT"   # Stage 4 + controls
python3 neuron_dropping.py   --data "$DATA" --out "$OUT" --mode original   # Stage 5
python3 neuron_dropping.py   --data "$DATA" --out "$OUT" --mode strict
python3 make_figures.py      --data "$DATA" --out "$OUT"   # Figures 2-4
echo "Done. Results and figures are in $OUT/"
