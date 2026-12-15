#!/usr/bin/env bash
# Run inside the private NAS job directory, independent of the SSH connection.
set -euo pipefail
umask 077
job=$PWD
deploy=$(dirname "$job")
window=${1:?total seconds}
other=${2:?verified third-party PID}
[[ $window =~ ^[0-9]+$ && $other =~ ^[1-9][0-9]*$ ]] && ((window > 1350)) || exit 1
tag=$(date -u +%Y%m%dT%H%M%SZ)
guard="tokenes-r-judge-guard-$tag"
reader="tokenes-r-judge-14b-$tag"
switch="$deploy/$guard"
exec 9> "$job/window.lock"
flock -n 9
sha256sum -c checksums
python3 -B judge_remote.py
mkdir "$switch" "$deploy/$reader" "$job/$tag"
echo "$tag" > "$job/latest"
exec > "$job/$tag/window.log" 2>&1
for file in switch-gpu3.command.sh start-14b-nas.command.sh; do
    sed "s/tokenes-r-formal-14b-tfds-001/$reader/g" "$file" > "$switch/$file"
    bash -n "$switch/$file"
done
cp p2_nas_reader.py "$deploy/$reader/"
echo "$other" > "$switch/gpu3-other-pid"
echo "$((window - 450))" > "$switch/window-seconds"
tmux display-message -p -t qwen25-8002:0.0 '#{pane_pid}' > "$switch/7b.expected-pid"
bash "$switch/switch-gpu3.command.sh" --check

recover() {
    local rc=$? status=''
    trap - EXIT HUP INT TERM
    touch "$switch/cleanup.request"
    for _ in {1..220}; do
        if test -s "$switch/7b-restore.status"; then
            status=$(cat "$switch/7b-restore.status")
            break
        elif test -s "$switch/exit.status"; then
            status=not_switched
            break
        fi
        sleep 2
    done
    echo "$status" > "$job/$tag/7b-restore.status"
    cat "$switch/switch.log" > "$job/$tag/recovery.log" || rc=1
    test "$status" = restored || rc=1
    echo "$rc" > "$job/$tag/exit.status"
    exit "$rc"
}
trap recover EXIT
trap 'exit 130' HUP INT TERM
deadline=$(($(date +%s)+window-450))
echo "cleanup deadline $deadline"
tmux new-session -d -s "$guard" -c "$switch" 'exec bash switch-gpu3.command.sh'
for _ in {1..120}; do
    test ! -e "$switch/exit.status"
    if curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:8003/health >/dev/null 2>&1; then
        for attempt in 1 2 3; do
            code=0
            python3 -Bu judge_remote.py "$deadline" || code=$?
            if ((code != 2 || attempt == 3)); then exit "$code"; fi
        done
    fi
    sleep 2
done
exit 1
