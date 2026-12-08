#!/usr/bin/env bash
# Fetch the fixed G1 release. A successful exit verifies all 41 source files.
set -euo pipefail
umask 077
root=${1:?Usage: wiki_download.sh G1_ROOT}
workers=${G1_DOWNLOAD_WORKERS:-4}
[[ "$workers" =~ ^[1-8]$ ]]
rate="$((24 / workers))M"
mkdir -p "$root/raw"
exec 8>>"$root/download.lock"
flock -n 8

revision=b04c8d1ceb2f5cd4588862100d08de323dccfbaa
base=https://huggingface.co/datasets/wikimedia/wikipedia
tree="$root/source-tree.json"
tree_digest=66b3a63005acf429f436dcf1c665ae8e9eea7257a4d464b7f9c0313b976b3ef1
verify_tree() { printf '%s  %s\n' "$tree_digest" "$1" | sha256sum --check --status; }
if [[ ! -f "$tree" ]]; then
  curl --fail --location --silent --show-error --retry 3 --connect-timeout 30 --max-time 120 \
    "https://huggingface.co/api/datasets/wikimedia/wikipedia/tree/$revision/20231101.en" -o "$tree.part"
  verify_tree "$tree.part"
  mv -T "$tree.part" "$tree"
fi
verify_tree "$tree"

python3 - "$tree" > "$root/sources.tsv.part" <<'PY'
import json
import re
import sys
from pathlib import Path

files = sorted(json.loads(Path(sys.argv[1]).read_text()), key=lambda item: item["path"])
expected = [f"20231101.en/train-{i:05d}-of-00041.parquet" for i in range(41)]
if [item["path"] for item in files] != expected or sum(item["size"] for item in files) != 11630929031:
    raise ValueError("Unexpected Wikipedia source tree")
for item in files:
    digest = item["lfs"]["oid"]
    if item["size"] != item["lfs"]["size"] or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError(f"Invalid LFS metadata for {item['path']}")
    print(digest, item["size"], item["path"], sep="\t")
PY
if [[ -f "$root/sources.tsv" ]]; then
  cmp "$root/sources.tsv" "$root/sources.tsv.part"
fi
mv -T "$root/sources.tsv.part" "$root/sources.tsv"

verified() {
  [[ $(stat -c %s "$1") -eq "$size" ]] &&
    printf '%s  %s\n' "$digest" "$1" | sha256sum --check --status
}
download_shard() {
  local digest=$1 size=$2 relative=$3
  local raw="$root/raw/${relative##*/}"
  if [[ -f "$raw" ]]; then
    verified "$raw" || { printf 'Failed verification: %s\n' "$relative" >&2; exit 1; }
    return
  fi
  local start=$SECONDS
  local part="$raw.part"
  if [[ -f "$part" ]] && [[ $(stat -c %s "$part") -ge "$size" ]] && ! verified "$part"; then
    mv -T "$part" "$(mktemp "$raw.invalid.XXXXXX")"
  fi
  if [[ ! -f "$part" ]] || [[ $(stat -c %s "$part") -lt "$size" ]]; then
    curl --fail --location --silent --show-error --retry 4 --connect-timeout 30 \
      --speed-time 60 --speed-limit 32768 --limit-rate "$rate" --continue-at - \
      "$base/resolve/$revision/$relative?download=true" -o "$part"
  fi
  verified "$part" || { printf 'Failed verification: %s\n' "$relative" >&2; exit 1; }
  mv -T "$part" "$raw"
  printf '%s\t%s\t%s\n' "${relative##*/}" "$size" "$((SECONDS - start))"
}

download_worker() {
  local worker=$1 ordinal=0 digest size relative
  while IFS=$'\t' read -r digest size relative; do
    if (( ordinal % workers == worker )); then
      download_shard "$digest" "$size" "$relative"
    fi
    ordinal=$((ordinal + 1))
  done < "$root/sources.tsv"
}

jobs=()
for ((worker=0; worker<workers; worker++)); do
  download_worker "$worker" &
  jobs+=("$!")
done
status=0
for job in "${jobs[@]}"; do
  wait "$job" || status=1
done
[[ "$status" -eq 0 ]]
printf 'Verified all source shards.\n'
