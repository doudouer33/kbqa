#!/usr/bin/env bash
# Run from kbqa under tmux after --prepare. Re-read GPU 3 at each window.
set -euo pipefail
umask 077
work=tokenes_r/cache/learning_curve-2000
test -s "$work/reader/input_profile.json"
export PYTHONPATH="$PWD:$PWD/$work/deps${PYTHONPATH:+:$PYTHONPATH}"
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
remote=(ssh -S none -o ClearAllForwardings=yes -o BatchMode=yes -o ConnectTimeout=20 a800)
"${remote[@]}" 'set -e
nvidia-smi -i 3 --query-gpu=index,uuid,memory.free --format=csv
ss -ltnp | grep -E "800[23] "
curl -fsS http://127.0.0.1:8002/v1/models
curl -fsS http://127.0.0.1:8002/metrics | grep "^vllm:num_requests"'
apps=$("${remote[@]}" 'nvidia-smi -i 3 --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits')
echo "$apps"
others=$(awk -F, '
    NF!=2 || $1 !~ /^[0-9]+$/ || $2 !~ /^ *[0-9]+$/ {bad=1}
    $2>=60000 {reader++; next}
    {sum+=$2; ids=ids sep $1; sep=","}
    END {if (bad || reader!=1 || sum>6800) exit 1; print (ids ? ids : "none")}
' <<<"$apps")
exec bash tokenes_r/ops/prompt_compare_gpu.sh "$work/reader" "${1:?total seconds}" "$others" --learning-curve
