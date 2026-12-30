#!/usr/bin/env bash
# Run from kbqa/ with the original Python environment activated.
set -euo pipefail
umask 077
run=$1
action=$2
[[ "$run" =~ ^p23[A-Za-z0-9_-]{1,61}$ ]] || exit 2
work=tokenes_r/cache/task2_rescue/$run
[[ ! -L "$work" ]] || exit 2
mkdir -p "$work"/{logs,mpl}
exec 9>"$work/stage.lock"
flock -n 9 || { echo 'A controller for this run is active.' >&2; exit 1; }
log=$(mktemp -d "$work/logs/$action-$(date -u +%Y%m%dT%H%M%SZ)-XXXX")
exec > >(tee -a "$log/stdout") 2>&1
trap 'rc=$?; date -u +%FT%TZ >"$log/end"; echo "$rc" >"$log/exit"; exit "$rc"' EXIT
date -u +%FT%TZ >"$log/start"
git rev-parse HEAD >"$log/git"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD/tokenes_r/cache/task2_rescue/deps:$PWD"
export MPLCONFIGDIR="$PWD/$work/mpl" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
function run_rescue_module() {
    local module=$1
    shift
    echo "$(date -u +%FT%TZ) $module $*"
    python -m "tokenes_r.experiments.rescue_p23.$module" "$run" "$@"
}
function run_rescue_tests() {
    python -m unittest tokenes_r.tests.test_rescue_p23 tokenes_r.tests.test_task2_rescue \
        tokenes_r.tests.test_docs tokenes_r.tests.test_g2 tokenes_r.tests.test_learning_curve
}
function prepare_rescue_inputs() {
    run_rescue_tests
    run_rescue_module prepare
    run_rescue_module train smoke
    run_rescue_module logistic history
    run_rescue_module logistic fixed
    run_rescue_module logistic control
}
function summarize_rescue_results() {
    local part=$1
    run_rescue_module collate "$part"
    run_rescue_module route "$part"
    run_rescue_module classification control
    run_rescue_module classification "$part"
    run_rescue_module routing_eval "$part"
    run_rescue_module mechanism "$part"
    run_rescue_module audit
    run_rescue_module verify "$part"
}
case "$action" in
    tests) run_rescue_tests ;;
    prepare) prepare_rescue_inputs ;;
    first|rest|all) run_rescue_module train "$action" ;;
    preliminary) summarize_rescue_results first ;;
    final) summarize_rescue_results final ;;
    verify) run_rescue_module verify final ;;
    *) echo 'Expected tests, prepare, first, rest, all, preliminary, final or verify.' >&2; exit 2 ;;
esac
