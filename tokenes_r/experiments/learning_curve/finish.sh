#!/usr/bin/env bash
# Only run after a successful final window and verified service recovery.
set -euo pipefail
umask 077
work=tokenes_r/cache/learning_curve-2000
audit=${1:?path to final gpu audit directory}
test "$(cat "$audit/7b-restore.status")" = restored
test -s "$audit/7b-restored-service.json"
test -z "$(ss -H -ltn '( sport = :18001 )')"
export PYTHONPATH="$PWD:$PWD/$work/deps" MPLCONFIGDIR="$PWD/$work/mpl"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
lc=tokenes_r.experiments.learning_curve
"${READER_PYTHON:?}" -m "$lc.reader" --audit
"${CPU_PYTHON:?}" -m "$lc.labels"
"$CPU_PYTHON" -m "$lc.train" --full
"$CPU_PYTHON" -m "$lc.metrics" --full
"$CPU_PYTHON" -m "$lc.intervals"
"$CPU_PYTHON" -m "$lc.plot"
"$CPU_PYTHON" -m "$lc.report"
