#!/usr/bin/env bash
set -euo pipefail
umask 077
# Run from the repository root after CPU preflight.
ops=tokenes_r/cache/formal-reader-tfds-shared-001-ops
output=${1:?prepared comparison run directory required}
window=${2:?14B recovery timer in seconds required}
[[ "$window" =~ ^[1-9][0-9]*$ ]] && (( window > 900 ))
other_pid=${3:?observed independent GPU process ID required}
if [[ "${4:-}" == --learning-curve ]]; then
    [[ "$other_pid" == none || "$other_pid" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] || exit 2
else
    [[ "$other_pid" =~ ^[1-9][0-9]*$ ]] || exit 2
fi
comparison=(-m tokenes_r.ops.prompt_compare --output "$output")
pilot=pilot
timed_run=0
if [[ $# -eq 4 && "$4" == --formal-v6 ]]; then
    comparison=(-m tokenes_r.ops.formal_original --output "$output")
    pilot=probe
elif [[ $# -eq 4 && ( "$4" == --formal-v6-perturbations || "$4" == --judge-v6 || "$4" == --learning-curve ) ]]; then
    if [[ "$4" == --learning-curve ]]; then
        comparison=(-m tokenes_r.experiments.learning_curve.reader --output "$output")
    elif [[ "$4" == --judge-v6 ]]; then
        comparison=(-m tokenes_r.ops.judge_run --output "$output")
    else
        comparison=(-m tokenes_r.ops.formal_perturbations --output "$output")
    fi
    # For this mode the supplied window includes the original 7B recovery.
    total_window=$window
    (( total_window > 1350 ))
    reserve=450
    if [[ "$4" == --learning-curve ]]; then reserve=900; fi
    window=$((total_window - reserve))
    timed_run=1
elif [[ $# -eq 4 ]]; then
    comparison=(-m tokenes_r.ops.prompt_compare_v6 --output "$output" --baseline "$4")
elif [[ $# -ne 3 ]]; then
    exit 2
fi
repo=$PWD
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$repo:/tmp/tokenes-r-p1-deps.s6ohAo${PYTHONPATH:+:$PYTHONPATH}"
reader_python=/media/data/conda/dengxin/vllm/bin/python
remote_base=/nas/luoyichen/vllm-deploy/tokenes_r
suffix=$(date -u +%Y%m%dT%H%M%SZ)
remote_session="tokenes-r-prompt-gpu3-$suffix"
remote_reader="tokenes-r-prompt-14b-$suffix"
switch_dir="$remote_base/$remote_session"
run_dir="$remote_base/$remote_reader"
local_audit="$output/gpu-$suffix"
mkdir "$local_audit"
ssh_options=(-o BatchMode=yes -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -o ConnectTimeout=25 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
remote=(ssh -S none -o ClearAllForwardings=yes "${ssh_options[@]}" a800)
control_dir="$(mktemp -d /tmp/tokenes-formal.XXXXXX)"
switch_requested=0
generation_pid=
verify_script=tokenes_r/cache/p2-prompt-005/verify-reader.py
if [[ "${4:-}" == --judge-v6 || "${4:-}" == --learning-curve ]]; then
    # Keep all original service checks. Allow a slower tunnel to return metadata.
    sed -E 's/timeout=(5|10)\)/timeout=30)/g' "$verify_script" > "$local_audit/verify-reader.py"
    verify_script="$local_audit/verify-reader.py"
fi

verify_service() {
    local attempt
    for attempt in 1 2 3; do
        if "$reader_python" "$verify_script" "$1" > "$local_audit/$1-verify-$attempt.tmp"; then
            cat "$local_audit/$1-verify-$attempt.tmp"
            return 0
        fi
        sleep 2
    done
    return 1
}

cleanup() {
    local code=$? status=
    trap - EXIT INT TERM HUP
    if [[ -n "$generation_pid" ]]; then
        kill -TERM "$generation_pid" 2>/dev/null || true
        wait "$generation_pid" || true
    fi
    if (( switch_requested )); then
        remote=(ssh -S none -o ClearAllForwardings=yes "${ssh_options[@]}" a800)
        "${remote[@]}" "touch '$switch_dir/cleanup.request'" || true
        for _ in {1..225}; do
            status=$("${remote[@]}" "if test -f '$switch_dir/7b-restore.status'; then cat '$switch_dir/7b-restore.status'; elif test -f '$switch_dir/exit.status'; then printf not_switched; fi") || true
            [[ -z "$status" ]] || break
            sleep 4
        done
        printf '%s\n' "$status" > "$local_audit/7b-restore.status"
        "${remote[@]}" "cat '$switch_dir/switch.log'; ss -H -ltnp '( sport = :8002 or sport = :8003 )'"             > "$local_audit/recovery.log" 2>&1 || code=1
        "${remote[@]}" "cat '$run_dir/vllm.log'" > "$local_audit/14b-vllm.log" 2>&1 || true
        if [[ "$status" == restored || "$status" == not_switched ]]; then
            verify_service 7b > "$local_audit/7b-restored-service.json" || code=1
            rg -q 'enable_prefix_caching=.*False' "$local_audit/7b-restored-service.json" || code=1
        else
            code=1
        fi
    fi
    if [[ -S "$control_dir/control" ]]; then
        ssh -S "$control_dir/control" "${ssh_options[@]}" -O exit a800             >> "$local_audit/tunnel.log" 2>&1 || code=1
    fi
    rmdir "$control_dir" || true
    [[ -z "$(ss -H -ltn '( sport = :18001 )')" ]] || code=1
    printf "exit=%s audit=%s\n" "$code" "$local_audit"
    exit "$code"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP

test "$(grep -c ': OK$' "$ops/14b-checkpoint-verify.log")" -eq 18
test -z "$(ss -H -ltn '( sport = :18001 )')"
test -s "$output/input_profile.json"
test -s "$output/manifest.json"
if [[ "$pilot" == probe ]] || (( timed_run )); then
    /media/data/conda/dengxin/vllm/bin/python - "$ops" "$output" "$4" <<'PY'
import sys
from pathlib import Path
from tokenes_r.g0 import sha256
from tokenes_r.ops.formal_original import DEPLOYMENT_SHA, PROMPT, read_json

ops, output = map(Path, sys.argv[1:3])
config = read_json(output / "manifest.json")["config"]
if sys.argv[3] == "--judge-v6":
    from tokenes_r.ops.judge_pack import workload, samples
    _, req, rows = workload(output)
    samples(req, rows)
elif config["prompt"] != PROMPT:
    raise SystemExit("Frozen V6 prompt differs")
if (config["deployment_sha256"] != DEPLOYMENT_SHA
        or any(sha256(ops / name) != digest for name, digest in DEPLOYMENT_SHA.items())):
    raise SystemExit("Frozen V6 deployment differs")
PY
fi
verify_service 7b > "$local_audit/7b-before-service.json"
rg -q 'enable_prefix_caching=.*False' "$local_audit/7b-before-service.json"
if (( timed_run )); then
    exec 9> "$output/.gpu-window.lock"
    flock -n 9
    test -z "$(ss -H -ltn '( sport = :18001 )')"
fi
# Establish the dedicated tunnel before switching. Reuse it for guard polling
# so a slow new SSH handshake cannot abort a healthy model startup.
open_reader_tunnel() {
    ssh -fNT -M -S "$control_dir/control" "${ssh_options[@]}" -o ExitOnForwardFailure=yes     -L 127.0.0.1:18001:127.0.0.1:8003 a800
}
open_reader_tunnel
remote=(ssh -S "$control_dir/control" -o ClearAllForwardings=yes "${ssh_options[@]}" a800)
"${remote[@]}" "set -eu; umask 077; mkdir '$switch_dir' '$run_dir'; printf '%s\n' '$other_pid' > '$switch_dir/gpu3-other-pid'"
for file in start-14b-nas.command.sh switch-gpu3.command.sh; do
    source_file="$ops/$file"
    if [[ "${4:-}" == --learning-curve && "$file" == switch-gpu3.command.sh ]]; then
        "$reader_python" -m tokenes_r.experiments.learning_curve.guard
        source_file="$output/../$file"
    fi
    sed "s/tokenes-r-formal-14b-tfds-001/$remote_reader/g" "$source_file" |
        "${remote[@]}" "umask 077; cat > '$switch_dir/$file'; bash -n '$switch_dir/$file'"
done
"${remote[@]}" "umask 077; cat > '$run_dir/p2_nas_reader.py'" < "$ops/p2_nas_reader.py"
"${remote[@]}" "umask 077; printf '%s\n' '$window' > '$switch_dir/window-seconds'; tmux display-message -p -t qwen25-8002:0.0 '#{pane_pid}' > '$switch_dir/7b.expected-pid'"
"${remote[@]}" "cd '$switch_dir' && bash switch-gpu3.command.sh --check" > "$local_audit/switch-preflight.log"
if (( timed_run )); then
    started_epoch=$(date +%s)
    deadline=$((started_epoch + window))
    printf 'total_window_seconds=%s\nstarted_epoch=%s\ncleanup_epoch=%s\nhard_end_epoch=%s\n' \
        "$total_window" "$started_epoch" "$deadline" "$((started_epoch + total_window))" > "$local_audit/window.txt"
fi
switch_requested=1
"${remote[@]}" "tmux new-session -d -s '$remote_session' -c '$switch_dir' 'exec bash switch-gpu3.command.sh'"
ready=0
for i in {1..100}; do
    if curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:18001/health >/dev/null 2>&1; then
        ready=1
        break
    fi
    if (( i % 5 == 0 )); then
        "${remote[@]}" "test ! -e '$switch_dir/exit.status'" || break
    fi
    sleep 2
done
test "$ready" -eq 1
verify_service 14b > "$local_audit/14b-ready.json"
rg -q 'enable_prefix_caching=.*False' "$local_audit/14b-ready.json"

if (( timed_run )); then
    for attempt in 1 2 3; do
        code=0
        "$reader_python" "${comparison[@]}" --deadline-epoch "$deadline" \
            > "$local_audit/generate-$attempt.log" 2>&1 &
        generation_pid=$!
        wait "$generation_pid" || code=$?
        generation_pid=
        if (( code != 2 || attempt == 3 )); then exit "$code"; fi
        if ! curl --noproxy '*' -fsS --max-time 8 http://127.0.0.1:18001/health; then
            [[ "${4:-}" == --learning-curve ]] || exit 2
            # Reconnect only to this window, with a fresh identity check.
            connected=0
            for retry in 1 2 3; do
                sleep 5
                ssh -S none -o ClearAllForwardings=yes "${ssh_options[@]}" a800 \
                    "test ! -e '$switch_dir/exit.status' && tmux has-session -t '=$remote_reader'" || continue
                if [[ -z "$(ss -H -ltn '( sport = :18001 )')" ]]; then
                    open_reader_tunnel || continue
                fi
                ssh -S "$control_dir/control" -O check a800 || continue
                verify_service 14b > "$local_audit/reconnected-$attempt.json" || continue
                connected=1
                break
            done
            test "$connected" -eq 1
        fi
    done
fi

stage() {
    local phase=$1 attempt rc
    for attempt in 1 2 3; do
        rc=0
        /usr/bin/time -f 'wall_seconds=%e exit=%x' \
            "$reader_python" "${comparison[@]}" "--$phase" \
            > "$local_audit/$phase-$attempt.log" 2>&1 || rc=$?
        if [[ "$rc" != 2 ]]; then return "$rc"; fi
        if (( attempt < 3 )); then
            curl --noproxy '*' -fsS --max-time 8 http://127.0.0.1:18001/health
        fi
    done
    return 2
}

stage "$pilot"
stage generate
