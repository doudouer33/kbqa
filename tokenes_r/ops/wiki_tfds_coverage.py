"""Gate the TFDS index on the same direct-title FRAMES-dev coverage as the old snapshot."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import json
from pathlib import Path

from ..frames_gate0 import article_key
from ..g1_coverage import EN, classify, gold_keys, title_key, title_spelling
from ..g1_retrieval import read_sample
from ..g1_samples import jsonl
from ..storage import export_json
from .wiki_tfds_download import ARTICLES, OBJECTS_SHA256, SHARDS, SNAPSHOT, VERSION, objects, publish, sha256, shard_name
from .wiki_tfds_records import read_articles, shard_lengths

THRESHOLD = Fraction(9, 10)
RULE = "g1-normalized-title-v1"
FROZEN_SAMPLE = Path(__file__).resolve().parents[1] / "g1_samples_v1.json"


def targets(questions):
    occurrences = Counter()
    spellings = defaultdict(set)
    links = defaultdict(set)
    for question in questions:
        if not question["gold_titles"]:
            continue
        dataset = question["dataset"]
        for (host, key), annotations in gold_keys(question).items():
            target = dataset, host, key
            occurrences[target] += 1
            links[target].update(annotations)
        locators = (map(article_key, question["gold_links"]) if dataset == "frames"
                    else ((EN, title) for title in question["gold_titles"]))
        for host, title in locators:
            spellings[dataset, host, title_key(title)].add(title_spelling(title))
    return occurrences, spellings, links


def scan_shard(task):
    root, shard, length, wanted, digest = task
    if sha256(root / "raw" / shard_name(shard)) != digest:
        raise ValueError(f"Official TFDS shard bytes changed: {shard_name(shard)}")
    matches = defaultdict(list)
    empty = 0
    for article_id, title, nonempty in read_articles(root, shard, length):
        if nonempty:
            key = title_key(title)
            if key in wanted:
                matches[key].append(dict(article_id=article_id, title=title))
        else:
            empty += 1
    return dict(matches), empty


def coverage(rows, occurrences, questions):
    by_dataset = {}
    for dataset in ("hotpotqa", "musique", "frames"):
        selected = [row for row in rows if row["dataset"] == dataset]
        keys = {(row["host"], row["title_key"]) for row in selected if row.get("snapshot")}
        total = sum(n for (name, _, _), n in occurrences.items() if name == dataset)
        found = sum(occurrences[dataset, host, key] for host, key in keys)
        counts = Counter()
        for question in questions:
            if question["dataset"] == dataset:
                gold = set(gold_keys(question))
                hits = len(gold & keys)
                counts["full" if hits == len(gold) else "partial" if hits else "zero"] += 1
        by_dataset[dataset] = dict(
            distinct_found=len(keys), distinct_total=len(selected), distinct_rate=len(keys) / len(selected),
            occurrence_found=found, occurrence_total=total, occurrence_rate=found / total,
            questions=dict(counts), statuses=dict(Counter(row["status"] for row in selected)),
        )
    return by_dataset


def prepare_replay(path, old):
    path.mkdir(parents=True, exist_ok=True)
    for name in ("samples.json", "questions.jsonl"):
        publish(path / name, (old / name).read_bytes())


def diagnose(root, old, output, workers):
    objects(root)
    raw_manifest = root / "source-sha256.txt"
    if not raw_manifest.is_file():
        raise ValueError("Run the verified full download before coverage")
    sample, questions = read_sample(old)
    if sample != json.loads(FROZEN_SAMPLE.read_bytes()):
        raise ValueError("Diagnostic inputs do not match the tracked frozen sample")
    occurrences, spellings, links = targets(questions)
    wanted = {key for _, host, key in occurrences if host == EN}
    lengths = shard_lengths(root)
    matches = defaultdict(list)
    total_empty = 0
    hashes = dict((name, digest) for digest, name in
                  (line.split("  ", 1) for line in raw_manifest.read_text().splitlines()))
    tasks = [(root, shard, length, wanted, hashes[f"raw/{shard_name(shard)}"])
             for shard, length in enumerate(lengths)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for shard, (found, empty) in enumerate(pool.map(scan_shard, tasks), 1):
            for key, candidates in found.items():
                matches[key].extend(candidates)
            total_empty += empty
            if shard % 32 == 0:
                print(f"Scanned {shard}/{SHARDS} verified TFRecord shards", flush=True)

    rows = []
    for dataset, host, key in sorted(occurrences):
        target = dataset, host, key
        hits = matches[key] if host == EN else []
        detail = classify((host, key), hits, None, {}, spellings[target])
        rows.append(dict(dataset=dataset, host=host, title_key=key, **detail,
                         gold_links=sorted(links[target])))
    old_path = old / "article_coverage.jsonl"
    old_rows = list(jsonl(old_path))
    if {(row["dataset"], row["host"], row["title_key"]) for row in old_rows} != occurrences.keys():
        raise ValueError("Previous coverage uses different gold locators")
    for row in old_rows:
        if row["status"] != "direct":
            if row.pop("snapshot", None):
                row["status"] = "title_absent"
            row.pop("live", None)
    before = coverage(old_rows, occurrences, questions)
    after = coverage(rows, occurrences, questions)
    frames = after["frames"]
    passed = Fraction(frames["distinct_found"], frames["distinct_total"]) >= THRESHOLD
    identity = dict(snapshot=SNAPSHOT, version=VERSION, articles_scanned=ARTICLES, shards=SHARDS,
                    empty_articles=total_empty, source_objects_sha256=OBJECTS_SHA256,
                    source_sha256_manifest=sha256(raw_manifest), title_match=RULE,
                    questions_sha256=sample["questions_sha256"])
    prepare_replay(output, old)
    old_compare = output / "20231101.en-direct"
    prepare_replay(old_compare, old)
    export_json(output / "article_coverage.jsonl", rows, lines=True)
    export_json(old_compare / "article_coverage.jsonl", old_rows, lines=True)
    export_json(old_compare / "article_coverage_manifest.json", dict(
        questions_sha256=sample["questions_sha256"], title_match=RULE, origin_sha256=sha256(old_path)))
    export_json(output / "article_coverage_manifest.json", dict(
        **identity, coverage_sha256=sha256(output / "article_coverage.jsonl")))
    result = dict(**identity, threshold=float(THRESHOLD), frames_natural_coverage_met=passed,
                  old_20231101_en_direct=before, tfds_20230601_en=after)
    export_json(output / "coverage_gate.json", result)
    print(json.dumps(result, indent=2), flush=True)
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "old", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    diagnose(args.root, args.old, args.output, args.workers)
