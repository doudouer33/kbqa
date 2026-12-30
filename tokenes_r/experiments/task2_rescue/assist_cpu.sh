#!/usr/bin/env bash
# Optional additional workers on two otherwise idle physical cores.
# First shard and stride are scheduling choices only, never inputs to the encoder.
set -euo pipefail
umask 077
run=${1:?RUN_ID}
first=${2:?FIRST_SHARD}
stride=${3:?STRIDE}
cores=${4:?comma_separated_physical_cpus}
[[ $run =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$ ]]
[[ $first =~ ^[0-9]+$ && $stride =~ ^[0-9]+$ && $cores =~ ^[0-9]+,[0-9]+$ ]]
((first > 1 && stride > 1))
base=tokenes_r/cache/task2_rescue/$run
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=1
test -s "$base/bge/smoke.json"
exec 9>"$base/bge/assist.lock"
flock -n 9
dir=$(mktemp -d "$base/logs/encode-$(date -u +%Y%m%dT%H%M%SZ)-assist-XXXX")
echo "$dir"
pids=()
IFS=',' read -r -a sets <<< "$cores"
for ((r=0; r<2; r++)); do
    (
        date -u +%FT%T.%NZ > "$dir/$r.start"
        rc=0
        nice -n 15 taskset -c "${sets[$r]}" python -u -c '
import sys
from tokenes_r.experiments.task2_rescue import encode
work = encode.roots(sys.argv[1])[0]
encode.worker(work, int(sys.argv[2]), int(sys.argv[3]))
' "$run" "$((first+r))" "$stride" > "$dir/$r.log" 2>&1 || rc=$?
        echo "$rc" > "$dir/$r.exit"
        date -u +%FT%T.%NZ > "$dir/$r.end"
        exit "$rc"
    ) &
    pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do
    wait "$pid" || rc=$?
done
echo "$rc" > "$dir/exit"
exit "$rc"
