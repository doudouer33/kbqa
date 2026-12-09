"""Build and verify a resumable TFDS Wikipedia index after the FRAMES coverage gate."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
from fractions import Fraction
from functools import partial
from importlib.metadata import version
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .wiki_passages import SEGMENTER, write_segment
from .wiki_tfds_coverage import RULE, THRESHOLD
from .wiki_tfds_download import ARTICLES, OBJECTS_SHA256, SNAPSHOT, VERSION, publish, sha256, shard_name
from .wiki_tfds_records import read_articles, shard_lengths

JAR_HASH = "69270ba4d160826953347411ce5d7e205ce363766a9cc72ac9da3b945341af83"
GROUP_SIZE = 4
INDEX_FLAGS = ("--collection", "JsonCollection", "--generator", "DefaultLuceneDocumentGenerator",
               "--language", "en", "--threads", "1", "--storeRaw")
FINAL = "tfds-20230601.en-v1-index"
JAVA_SOURCE = Path(__file__).with_name("WikiIndex.java")


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def accepted_gate(root, diagnostic):
    gate_path = diagnostic / "coverage_gate.json"
    gate = json.loads(gate_path.read_bytes())
    if not gate.get("frames_natural_coverage_met"):
        raise ValueError("TFDS FRAMES-dev 90% coverage gate has not passed")
    coverage_manifest = json.loads((diagnostic / "article_coverage_manifest.json").read_bytes())
    rate = gate["tfds_20230601_en"]["frames"]
    if (gate["threshold"] != float(THRESHOLD)
            or gate["title_match"] != RULE
            or gate["snapshot"] != SNAPSHOT or gate["version"] != VERSION
            or gate["articles_scanned"] != ARTICLES
            or rate["distinct_total"] != 621
            or Fraction(rate["distinct_found"], rate["distinct_total"]) < THRESHOLD
            or gate["source_objects_sha256"] != OBJECTS_SHA256
            or gate["source_sha256_manifest"] != sha256(root / "source-sha256.txt")
            or coverage_manifest["coverage_sha256"] != sha256(diagnostic / "article_coverage.jsonl")
            or coverage_manifest["questions_sha256"] != gate["questions_sha256"]):
        raise ValueError("TFDS source and the frozen FRAMES-dev 90% coverage gate must pass before indexing")
    return sha256(gate_path)


def check_index_files(index):
    subprocess.run(["sha256sum", "--check", "--status", "index.sha256"], cwd=index, check=True)


def count(java_index, index):
    return int(subprocess.check_output([*java_index, "count", index]))


def build_group(start, *, root, lengths, source_hashes, flags, java_index):
    shard_ids = range(start, min(start + GROUP_SIZE, len(lengths)))
    group_name = f"group-{start:05d}"
    recorded = {}
    for ordinal in shard_ids:
        relative = f"raw/{shard_name(ordinal)}"
        digest = source_hashes[relative]
        if sha256(root / relative) != digest:
            raise ValueError(f"TFDS shard bytes changed: {relative}")
        recorded[relative] = digest
    segment = root / "passages" / group_name
    records = (article for ordinal in shard_ids
               for article in read_articles(root, ordinal, lengths[ordinal], full=True))
    summary = write_segment(segment, dict(snapshot=SNAPSHOT, tfds_version=VERSION, segmenter=SEGMENTER,
                                          source_sha256=recorded),
                            records, sum(lengths[ordinal] for ordinal in shard_ids))
    target = root / "index-shards" / group_name
    identity = dict(flags=flags, jar_sha256=JAR_HASH, passages_sha256=sha256(segment / "manifest.json"),
                    documents=summary["passages"])
    if not target.exists():
        with TemporaryDirectory(prefix=f".{group_name}-", dir=target.parent) as temporary:
            stage = Path(temporary) / "shard"
            stage.mkdir()
            with (stage / "build.log").open("w") as log:
                result = subprocess.run([sys.executable, "-m", "pyserini.index.lucene", *flags,
                                         "--input", segment / "collection", "--index", stage / "index"],
                                        stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                (stage / "build.log").rename(target.parent / f"{Path(temporary).name}.failed.log")
                result.check_returncode()
            if count(java_index, stage / "index") != summary["passages"]:
                raise ValueError(f"Invalid staged index count: {group_name}")
            publish(stage / "identity.json", json_bytes(identity))
            stage.rename(target)
    if ((target / "identity.json").read_bytes() != json_bytes(identity)
            or count(java_index, target / "index") != summary["passages"]):
        raise ValueError(f"Invalid resumed index count: {group_name}")
    print(f"{group_name}: {identity['documents']} indexed passages", flush=True)
    return target, summary


def build(root, diagnostic, workers):
    gate_sha = accepted_gate(root, diagnostic)
    source_hashes = {name: digest for digest, name in
                     (line.split("  ", 1) for line in (root / "source-sha256.txt").read_text().splitlines())}
    lengths = shard_lengths(root)
    flags = list(INDEX_FLAGS)
    if version("pyserini") != "1.2.0":
        raise ValueError("G1 requires Pyserini 1.2.0")
    jar = Path(find_spec("pyserini").origin).parent / "resources/jars/anserini-1.1.1-fatjar.jar"
    if sha256(jar) != JAR_HASH:
        raise ValueError("G1 requires the accepted Anserini jar")
    jdk = Path(os.environ["JAVA_HOME"]) / "bin"
    tmp = root / "tmp"
    tmp.mkdir(exist_ok=True)
    os.environ.update(TMPDIR=str(tmp), JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=2 -Xmx8g",
                      CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    java = str(jdk / "java")
    subprocess.run([str(jdk / "javac"), "-d", str(tmp), "-cp", str(jar), str(JAVA_SOURCE)], check=True)
    java_index = [java, "-cp", f"{tmp}:{jar}", "WikiIndex"]

    (root / "index-shards").mkdir(exist_ok=True)
    group = partial(build_group, root=root, lengths=lengths, source_hashes=source_hashes, flags=flags,
                    java_index=java_index)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        groups = list(pool.map(group, range(0, len(lengths), GROUP_SIZE)))
    stats = {key: sum(summary[key] for _, summary in groups) for key in
             ("articles", "empty_articles", "words", "passages", "short_passages", "passage_bytes")}
    coverage = json.loads((diagnostic / "coverage_gate.json").read_bytes())
    if stats["articles"] != ARTICLES or stats["empty_articles"] != coverage["empty_articles"]:
        raise ValueError(f"Unexpected article counts: {stats}")
    if not 100 * (stats["passages"] - stats["short_passages"]) <= stats["words"] <= 100 * stats["passages"]:
        raise ValueError(f"Inconsistent segmentation totals: {stats}")
    publish(root / "corpus.json", json_bytes(stats))
    documents = stats["passages"]
    identity = dict(corpus=f"tfds-data/wikipedia/{SNAPSHOT}/{VERSION}", documents=documents,
                    groups={target.name: sha256(target / "identity.json") for target, _ in groups},
                    coverage_gate_sha256=gate_sha, source_sha256_manifest=sha256(root / "source-sha256.txt"),
                    code_sha256={path.name: sha256(path) for path in
                                 (Path(__file__), JAVA_SOURCE, Path(__file__).with_name("wiki_passages.py"),
                                  Path(__file__).with_name("wiki_tfds_records.py"))})
    final = root / FINAL
    if not final.exists():
        with TemporaryDirectory(prefix=".tfds-lucene-", dir=root) as temporary:
            stage = Path(temporary) / "published"
            stage.mkdir()
            subprocess.run([*java_index, "merge", stage / "index", str(documents),
                            *(target / "index" for target, _ in groups)], check=True)
            with (stage / "check-index.log").open("w") as log:
                subprocess.run([java, "-cp", jar, "org.apache.lucene.index.CheckIndex", stage / "index"],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            hashes = [f"{sha256(path)}  {path.relative_to(stage)}\n"
                      for path in sorted((stage / "index").iterdir()) if path.name != "write.lock"]
            publish(stage / "index.sha256", "".join(hashes).encode())
            publish(stage / "identity.json", json_bytes(identity))
            stage.rename(final)
    if (final / "identity.json").read_bytes() != json_bytes(identity) or count(java_index, final / "index") != documents:
        raise ValueError("Unexpected final index identity")
    check_index_files(final)
    print(json.dumps(stats, indent=2), flush=True)
    print(f"Verified index manifest SHA-256: {sha256(final / 'index.sha256')}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with (args.root / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build(args.root.resolve(), args.diagnostic.resolve(), args.workers)
