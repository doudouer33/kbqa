#!/usr/bin/env bash
# From kbqa root. Reads only path strings (never commands) from the previous runbooks.
set -euo pipefail
umask 077
run=${1:?usage: reproduce.sh RUN_ID preflight|tests|p0|prepare|encode|finish|p1|verify|resume|status}
stage=${2:?specify stage}
[[ $run =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$ ]]
[[ $stage =~ ^(preflight|tests|p0|prepare|encode|finish|p1|verify|resume|status)$ ]]
src=tokenes_r/experiments/task2_rescue
work=tokenes_r/cache/task2_rescue/$run
module=tokenes_r.experiments.task2_rescue
runbooks=tokenes_r/docs/runbooks
test -f "$src/preflight.py"
git check-ignore -q "$work/local"
test ! -L "$work"
py=${TASK2_PYTHON:-$(awk -F= '/^py=/{print $2;exit}' "$runbooks/G2_RUNBOOK.md")}
export BGE_MODEL=${BGE_MODEL:-$(awk '/tokenes_r.routing.encode /{for(i=1;i<NF;i++) if($i=="tokenes_r.routing.encode"){print $(i+1);exit}}' "$runbooks/G2_RUNBOOK.md")}
g=${G1_HOME:-$(awk -F= '/^g=/{print $2;exit}' "$runbooks/LEARNING_CURVE.md")}
export JAVA_HOME=${TASK2_JAVA_HOME:-$g/jdk}
jars=("$g"/env/lib/python*/site-packages/pyserini/resources/jars/*fatjar.jar)
export ANSERINI_JAR=${ANSERINI_JAR:-${jars[0]}}
test -x "$py" || { echo 'Set TASK2_PYTHON to the training Python.'; exit 1; }
export PATH="$(dirname "$py"):$PATH"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/tokenes_r/cache/task2_rescue/deps" MPLCONFIGDIR="$PWD/$work/mpl"
export PYTHONUNBUFFERED=1
if [[ $stage == status ]]; then
    exec "$py" -m "$module.progress" "$run"
fi
mkdir -p "$work/logs"
log=$(mktemp -d "$work/logs/$stage-$(date -u +%Y%m%dT%H%M%SZ)-XXXX")
echo "Logs: $log"
exec > >(tee -a "$log/run.log") 2>&1
date -u +%FT%T.%NZ > "$log/start"
git rev-parse HEAD > "$log/git"
trap 'rc=$?; echo "$rc" > "$log/exit"; date -u +%FT%T.%NZ > "$log/end"' EXIT
exec 8>"$work/stage.lock"
flock -n 8 || { echo 'Another stage is active. Use status.'; exit 1; }
execute() {
    local start rc=0
    start=$(date -u +%FT%T.%NZ)
    echo "[$start] $*"
    "$@" || rc=$?
    printf '%s\t%s\t%s\t%s\n' "$start" "$(date -u +%FT%T.%NZ)" "$rc" "$*" >> "$log/steps.tsv"
    return "$rc"
}
module_run() {
    local name=$1
    shift
    execute "$py" -m "$module.$name" "$run" "$@"
}
run_tests() {
    execute "$py" -m unittest tokenes_r.tests.test_task2_rescue tokenes_r.tests.test_docs \
        tokenes_r.tests.test_g2 tokenes_r.tests.test_learning_curve
}
preflight_run() {
    run_tests
    module_run preflight
    module_run index_check
}
p0_run() {
    module_run audit --smoke
    module_run audit
    module_run p0
    module_run p0_pairs
    module_run plots
    module_run verify_p0
}
prepare_run() {
    test -s "$work/p0.json"
    execute "$py" -c 'import sys; from tokenes_r.experiments.task2_rescue import features, common; features.basic(common.roots(sys.argv[1])[0])' "$run"
    module_run corpus
    module_run verify_design --basic
    module_run train --smoke
    module_run early prepare
    module_run early_scores
    module_run encode prepare
    OMP_NUM_THREADS=${DOC_THREADS:-9} MKL_NUM_THREADS=${DOC_THREADS:-9} module_run encode smoke
}
encode_run() {
    if [[ -s "$work/bge/complete.json" || -s "$work/bge/cuda/finished.json" ]]; then
        module_run progress
    elif [[ -n ${TASK2_AUTHORIZED_GPU:-} || -s "$work/bge/cuda/device.json" ]]; then
        execute bash "$src/encode_gpu.sh" "$run"
    else
        execute bash "$src/encode_cpu.sh" "$run"
    fi
}
finish_run() {
    module_run doc_backend
    module_run early register
    module_run train
    module_run evaluate
    module_run cost
    module_run p1_plots
}
verify_run() {
    run_tests
    module_run preflight
    module_run index_check
    module_run verify
}
case "$stage" in
    preflight) preflight_run ;;
    tests) run_tests ;;
    p0) p0_run ;;
    prepare) prepare_run ;;
    encode) encode_run ;;
    finish) finish_run ;;
    p1) prepare_run; encode_run; finish_run ;;
    verify) verify_run ;;
    resume) preflight_run; p0_run; prepare_run; encode_run; finish_run; verify_run ;;
esac
