#!/bin/sh
# From kbqa root, using the original learning curve Python environment.
set -eu
out=${1:?pass a new output directory}
pkg=tokenes_r.experiments.sensitivity_weighting
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1
export MPLCONFIGDIR="$(mktemp -d)"
python -m unittest "$pkg".test_model tokenes_r.tests.test_g2 tokenes_r.tests.test_learning_curve
for step in run evaluate plot verify; do
    python -m "$pkg.$step" "$out"
done
