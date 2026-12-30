"""C block. Read Lucene docFreq through the exact jar accepted for G1."""
from base64 import b64decode, b64encode
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np

from .common import (G1, JAR, SRC, atomic, digest, implementation, read, require, roots, savez,
                     seal, sealed, sha, stamp, verify)
from .features import corpus, sources, timings, validate
from .index_check import check


def run(work):
    start = stamp()
    check(work)
    code = implementation("config.py", "features.py", "corpus.py", "DocFreq.java", "index_check.py")
    root = work/"features"
    lock = root/"corpus.json"
    if lock.exists():
        info = sealed(lock)
        require(info["implementation"] == code, "C code")
        verify(root/"corpus.npz", info["sha256"])
        verify(root/"freq.tsv", info["freq_sha256"])
        return
    items, *_ = sources(work)
    ids = {digest("\0".join(q)): q for q in items}
    require(len(ids) == len(items), "digest collision")
    cfg = read(G1/"bm25/manifest.json")["config"]
    jar = Path(os.environ["ANSERINI_JAR"])
    verify(jar, JAR)
    java = Path(os.environ["JAVA_HOME"])/"bin/java"
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        src, dest = Path(tmp)/"q", Path(tmp)/"df"
        src.write_text("".join(h+"\t"+b64encode(items[q][0].encode()).decode()+"\n" for h, q in ids.items()))
        t = perf_counter()
        subprocess.run([java, "-Xmx2g", "-XX:ActiveProcessorCount=2", "-cp", jar, SRC/"DocFreq.java",
                        cfg["index_path"], src, dest, str(cfg["index_documents"])], check=True)
        seconds = perf_counter()-t
        with atomic(root/"freq.tsv") as f:
            f.write(dest.read_bytes())
    lines = (root/"freq.tsv").read_text().splitlines()
    lucene, analyzer, field, n, indexed = lines[0].split("\t")
    require(field == "contents" and analyzer == "io.anserini.analysis.DefaultEnglishAnalyzer"
            and int(n) == cfg["index_documents"], "field/analysis")
    data, times, stats, dfs, feature_t = {}, [], [], {}, []
    term_reads = calls = 0
    for line in lines[1:]:
        h, ns, miss, *pairs = line.split("\t")
        require(h in ids and h not in data, "C key")
        terms = {}
        for pair in pairs:
            term, df = pair.split(":")
            name = b64decode(term).decode()
            require(name not in terms and dfs.setdefault(name, int(df)) == int(df), "duplicate term or df")
            terms[name] = int(df)
        calls += int(miss)
        term_reads += len(terms)
        times.append(int(ns)*1e-9)
        t = perf_counter()
        data[h] = corpus(list(terms.values()), int(n))
        feature_t.append(perf_counter()-t)
    require(set(data) == set(ids) and len(dfs) == calls, "frequency cache")
    x = np.array([data[h] for h in ids])
    validate({"C": x}, len(items))
    path = root/"corpus.npz"
    savez(path, keys=np.array(list(items)), C=x)
    # Report only common, non-identifying terms in the public report.
    for word in ("world", "first", "film", "year", "name", "book", "music"):
        if word in dfs:
            stats.append([word, dfs[word]])
    seal(lock, dict(implementation=code, sha256=sha(path), freq_sha256=sha(root/"freq.tsv"),
                    lucene=lucene, analyzer=analyzer, field=field, n=int(n), indexed=int(indexed),
                    pyserini=cfg["pyserini"], jar_sha256=JAR, start=start, end=stamp(),
                    total_seconds=seconds, lookup=timings(sum(times), times), C=timings(sum(feature_t), feature_t),
                    term_reads=term_reads, calls=calls, cache_hits=term_reads-calls, examples=stats,
                    empty=int((x[:, 0] == 0).sum()), peak_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024))
    print("C", len(items), calls, lucene, analyzer, stats)


if __name__ == "__main__":
    run(roots(sys.argv[1])[0])
