#!/usr/bin/env bash
# Build verified corpus shards and a single Lucene index from wiki_download.sh.
set -euo pipefail
umask 077
root=${1:?Usage: wiki_build.sh G1_ROOT HOTPOTQA_QUESTIONS_JSONL}
questions=${2:?Expected the frozen P3 HotpotQA training questions}
workers=${G1_WORKERS:-2}
[[ "$workers" =~ ^[1-4]$ ]]
test -r "$questions"
questions=$(realpath "$questions")
root=$(realpath "$root")
mkdir -p "$root"/{passages,index-shards,tmp}
exec 9>>"$root/build.lock"
flock -n 9
export TMPDIR="$root/tmp" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export JAVA_TOOL_OPTIONS='-XX:ActiveProcessorCount=2 -Xmx8g'
export PATH="$root/env/bin:$PATH"
export JAVA_HOME=${JAVA_HOME:-"$root/jdk"}
export PATH="$JAVA_HOME/bin:$PATH"

jar=$(python - <<'PY'
from importlib.util import find_spec
from pathlib import Path

jars = list((Path(find_spec("pyserini").origin).parent / "resources/jars").glob("anserini-1.1.1-fatjar.jar"))
if len(jars) != 1:
    raise ValueError("Expected the Pyserini 1.2.0 / Anserini 1.1.1 jar")
print(jars[0])
PY
)
jar_digest=$(sha256sum "$jar" | cut -d ' ' -f 1)
[[ "$jar_digest" == 69270ba4d160826953347411ce5d7e205ce363766a9cc72ac9da3b945341af83 ]]
index_config='pyserini=1.2.0;collection=JsonCollection;generator=DefaultLuceneDocumentGenerator;language=en;threads=1;storeRaw=true'
javac -d "$root/tmp" -cp "$jar" tokenes_r/ops/WikiIndex.java
index_tool() { java -cp "$root/tmp:$jar" WikiIndex "$@"; }
read_count() { python -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"; }

wait_for_source() {
  while [[ ! -f "$1" ]]; do
    if flock -n "$root/download.lock" true && [[ ! -f "$1" ]]; then
      printf 'Download stopped before %s was published.\n' "${1##*/}" >&2
      return 1
    fi
    sleep 2
  done
}

build_shard() {
  local digest=$1 raw=$2 name=$3 data="$root/passages/$3" target="$root/index-shards/$3"
  local count data_digest fingerprint stage start
  wait_for_source "$raw"
  start=$SECONDS
  python -m tokenes_r.ops.wiki_passages "$raw" "$digest" "$data"
  printf 'segmentation_or_recheck %s seconds=%s\n' "$name" "$((SECONDS - start))"
  count=$(read_count "$data/manifest.json" passages)
  data_digest=$(sha256sum "$data/manifest.json" | cut -d ' ' -f 1)
  fingerprint=$(printf '%s\n' "$index_config" "$jar_digest" "$data_digest" | sha256sum | cut -d ' ' -f 1)
  if [[ ! -d "$target" ]]; then
    stage=$(mktemp -d "$root/index-shards/.$name.XXXXXX")
    /usr/bin/time -o "$stage/time.txt" -f 'wall_seconds=%e peak_rss_kib=%M exit=%x' \
      python -m pyserini.index.lucene --collection JsonCollection --generator DefaultLuceneDocumentGenerator \
      --language en --threads 1 --storeRaw --input "$data/collection" --index "$stage/index" \
      > "$stage/index.log" 2>&1
    [[ $(index_tool count "$stage/index") -eq "$count" ]]
    printf '%s\n' "$fingerprint" > "$stage/fingerprint"
    mv -T "$stage" "$target"
  fi
  [[ $(cat "$target/fingerprint") == "$fingerprint" ]]
  [[ $(index_tool count "$target/index") -eq "$count" ]]
  printf 'Indexed %s: %s documents\n' "$name" "$count"
}

build_worker() {
  local worker=$1 ordinal=0 digest size relative shard
  while IFS=$'\t' read -r digest size relative; do
    shard=${relative##*/}
    if (( ordinal % workers == worker )); then
      build_shard "$digest" "$root/raw/$shard" "${shard%.parquet}"
    fi
    ordinal=$((ordinal + 1))
  done < "$root/sources.tsv"
}

wait_for_source "$root/sources.tsv"
jobs=()
for ((worker=0; worker<workers; worker++)); do
  build_worker "$worker" > >(tee -a "$root/worker-$worker.log") 2>&1 &
  jobs+=("$!")
done
status=0
for job in "${jobs[@]}"; do
  wait "$job" || status=1
done
[[ "$status" -eq 0 ]]

indexes=()
article_ids=()
total=0
while IFS=$'\t' read -r digest size relative; do
  name=${relative##*/}
  name=${name%.parquet}
  data="$root/passages/$name"
  indexes+=("$root/index-shards/$name/index")
  article_ids+=("$data/article_ids.txt")
  total=$((total + $(read_count "$data/manifest.json" passages)))
done < "$root/sources.tsv"
[[ ${#indexes[@]} -eq 41 ]]

unique=$(LC_ALL=C sort -u -S 256M --parallel=2 "${article_ids[@]}" | wc -l)
python -m tokenes_r.ops.wiki_verify corpus "$root" "$unique" > "$root/corpus.json.part"
mv -T "$root/corpus.json.part" "$root/corpus.json"
revision=b04c8d1ceb2f5cd4588862100d08de323dccfbaa
final="$root/natural-v1"
if [[ ! -e "$final" ]]; then
  stage=$(mktemp -d "$root/.natural-v1.XXXXXX")
  /usr/bin/time -o "$stage/merge-time.txt" -f 'wall_seconds=%e peak_rss_kib=%M exit=%x' \
    java -cp "$root/tmp:$jar" WikiIndex merge "$stage/index" "$total" "${indexes[@]}"
  /usr/bin/time -o "$stage/check-time.txt" -f 'wall_seconds=%e peak_rss_kib=%M exit=%x' \
    java -cp "$jar" org.apache.lucene.index.CheckIndex "$stage/index" > "$stage/check-index.log" 2>&1
  printf '%s\n' "$revision" "$index_config" "$jar_digest" "$total" > "$stage/identity.txt"
  (cd "$root" && sha256sum index-shards/train-*/fingerprint) > "$stage/shards.sha256"
  (cd "$stage" && find index -type f ! -name write.lock -print0 | sort -z | xargs -0 sha256sum) > "$stage/index.sha256"
  mv -T "$stage" "$final"
else
  cmp "$final/identity.txt" <(printf '%s\n' "$revision" "$index_config" "$jar_digest" "$total")
  (cd "$final" && sha256sum --check --status index.sha256)
fi
[[ $(index_tool count "$final/index") -eq "$total" ]]
(cd "$root" && sha256sum --check --status "$final/shards.sha256")

if [[ ! -d "$root/top64-v1" ]]; then
  stage=$(mktemp -d "$root/.top64-v1.XXXXXX")
  python -m tokenes_r.ops.wiki_verify benchmark "$final/index" "$total" "$questions" "$stage" > "$stage/summary.json"
  sha256sum "$questions" | cut -d ' ' -f 1 > "$stage/questions.sha256"
  sha256sum "$final/index.sha256" | cut -d ' ' -f 1 > "$stage/index-manifest.sha256"
  (cd "$stage" && sha256sum retrieval.jsonl summary.json) > "$stage/outputs.sha256"
  mv -T "$stage" "$root/top64-v1"
fi
[[ $(cut -d ' ' -f 1 "$root/top64-v1/questions.sha256") == "$(sha256sum "$questions" | cut -d ' ' -f 1)" ]]
if [[ -f "$root/top64-v1/index-manifest.sha256" ]]; then
  [[ $(cat "$root/top64-v1/index-manifest.sha256") == "$(sha256sum "$final/index.sha256" | cut -d ' ' -f 1)" ]]
fi
(cd "$root/top64-v1" && sha256sum --check --status outputs.sha256)
{
  du -s -B1 "$root"/{raw,passages,index-shards,natural-v1,top64-v1,env,tmp}
  du -s -B1 "$root"
} > "$root/storage.tsv"
cat "$root/corpus.json" "$root/top64-v1/summary.json"
