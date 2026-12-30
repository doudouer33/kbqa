#!/usr/bin/env bash
# Explicit opt-in only. This script never selects an arbitrary idle GPU.
set -euo pipefail
umask 077
run=${1:?RUN_ID}
[[ $run =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$ ]]
[[ ${TASK2_AUTHORIZED_GPU:-} =~ ^[0-9]+$ ]] || { echo "Missing explicitly authorized card"; exit 1; }
base=tokenes_r/cache/task2_rescue/$run
test -s "$base/bge/smoke.json"
export CUDA_VISIBLE_DEVICES=$TASK2_AUTHORIZED_GPU CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
log=$(mktemp -d "$base/logs/cuda-$(date -u +%Y%m%dT%H%M%SZ)-XXXX")
echo "$log"
date -u +%FT%T.%NZ > "$log/start"
rc=0
python -u -m tokenes_r.experiments.task2_rescue.accelerate "$run" > "$log/run.log" 2>&1 || rc=$?
date -u +%FT%T.%NZ > "$log/end"
echo "$rc" > "$log/exit"
tail -4 "$log/run.log"
exit "$rc"
