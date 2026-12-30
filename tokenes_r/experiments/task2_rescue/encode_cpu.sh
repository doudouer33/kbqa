#!/usr/bin/env bash
# Pin each low-priority worker to a separate physical socket, never to a GPU.
set -euo pipefail
umask 077
run=${1:?specify run id}
[[ $run =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$ ]]
module=tokenes_r.experiments.task2_rescue.encode
base=tokenes_r/cache/task2_rescue/$run
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${DOC_THREADS:-9} MKL_NUM_THREADS=${DOC_THREADS:-9}
export OMP_WAIT_POLICY=PASSIVE
export KMP_BLOCKTIME=1
test -s "$base/bge/smoke.json"
mapfile -t sets < <(python - <<'PY'
import os, pathlib, collections
nodes = collections.defaultdict(dict)
for i in sorted(os.sched_getaffinity(0)):
    top = pathlib.Path(f"/sys/devices/system/cpu/cpu{i}/topology")
    socket = int((top/"physical_package_id").read_text())
    core = int((top/"core_id").read_text())
    nodes[socket].setdefault(core, i)
n = int(os.environ["OMP_NUM_THREADS"])
for _, cores in sorted(nodes.items())[:2]:
    if len(cores) >= n:
        print(",".join(map(str, list(cores.values())[:n])))
PY
)
workers=${#sets[@]}
((workers > 0)) || { echo 'Set DOC_THREADS to a positive available physical core count per socket'; exit 1; }
mkdir -p "$base/logs"
exec 9>"$base/bge/controller.lock"
flock -n 9
start=$(date -u +%Y%m%dT%H%M%SZ)
dir=$(mktemp -d "$base/logs/encode-$start-XXXX")
echo "$dir"
pids=()
for ((rank=0; rank<workers; rank++)); do
    (
        date -u +%FT%T.%NZ > "$dir/$rank.start"
        rc=0
        nice -n 10 taskset -c "${sets[$rank]}" python -u -m "$module" "$run" worker \
            --rank "$rank" --workers "$workers" > "$dir/$rank.log" 2>&1 || rc=$?
        echo "$rc" > "$dir/$rank.exit"
        date -u +%FT%T.%NZ > "$dir/$rank.end"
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
