#!/usr/bin/env bash
# Reproduce all Task 1 numbers of the paper from the released weights (one GPU, ~1 h with a fast disk).
#
#   bash scripts/reproduce_paper.sh /path/to/Dataset20260630 /path/to/GRDisaster_weights [data/vgi_original]
#
# 1. builds the retrieval trees (VGI from the original PhotoMappers downloads if the third argument is
#    given, otherwise from the dataset release),
# 2. evaluates all DINO backbones and the ConvNeXt baseline -> runs/reproduce/{tables,predictions},
# 3. computes the distance metrics (PLONK predictions are taken from results/predictions),
# 4. compares everything with the reference results in results/.
set -euo pipefail
cd "$(dirname "$0")/.."
DATASET="${1:?dataset root with VGI/ SVI/ RSI/}"; WEIGHTS="${2:?weights folder}"; VGI="${3:-}"
OUT=runs/reproduce

python scripts/build_dataset.py --dataset-root "$DATASET" ${VGI:+--vgi-dir "$VGI"}
python scripts/evaluate.py --weights "$WEIGHTS" --backbones dinov3_l dinov3_b dinov2_l dinov2_b convnext_b --out "$OUT"
cp results/predictions/plonk_*_test.csv "$OUT/predictions/"
python scripts/geo_metrics.py --predictions "$OUT/predictions" --out "$OUT/tables"
python scripts/compare_results.py "$OUT"
