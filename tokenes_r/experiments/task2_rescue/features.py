"""Label-free, row-local Q/R/C/D/S features from frozen inputs."""
from dataclasses import dataclass
import re
import unicodedata
from time import perf_counter

import numpy as np
from scipy.special import softmax, xlogy

from ...routing.ordinal import retrieval
from .common import (G1, G2, OLD, LC, POS, check_files, digest, implementation, key, read,
                     require, rows, rss, same_keys, save, savez, seal, sealed, sha, stamp, unique,
                     verify)
from .config import COLUMNS, STOP


@dataclass(frozen=True)
class Passage:
    article: str
    title: str
    body: str
    score: float

    def text(self):
        return self.title + "\n" + self.body


def project(q, record):
    """Only this projection is available to the text and score computations."""
    return q["question"], tuple(Passage(h["article_id"], h["title"], h["text"], h["score"])
                                for h in record["hits"])


def sources(work):
    pf = sealed(work/"preflight.json")
    hashes = {r["path"]: r["sha256"] for r in pf["files"]}
    items, query, lengths, seen = {}, [], [], {}
    for pool, retriever, vectors in [(OLD, G1, G2), (LC, LC, LC)]:
        qp, rp, vp = pool/"questions.jsonl", retriever/"bm25/retrieval.jsonl", vectors/"features.npz"
        for p in (qp, rp, vp):
            verify(p, hashes[str(p)])
        qs, docs = unique(rows(qp)), unique(rows(rp))
        same_keys(qs, docs, "question and retrieval")
        with np.load(vp) as data:
            require(str(data["questions"]) == sha(qp), "query order")
            require(len(qs) == len(data["x"]), "query rows")
            query.append(data["x"].astype(np.float64))
        for ident, q in qs.items():
            require(ident not in items, "question overlap")
            text, passages = project(q, docs[ident])
            require(len(passages) == 64, "length")
            for h, p in zip(docs[ident]["hits"], passages):
                content = (p.title, p.body, p.article)
                require(seen.setdefault(h["id"], content) == content, "inconsistent paragraph ID")
            items[ident] = text, passages
            lengths.append(len(terms(text)))
    return items, np.vstack(query), np.array(lengths), len(seen)


def documents(items):
    texts = {}
    indices = {}
    lookup = []
    for _, passages in items.values():
        row = []
        for p in passages:
            text = p.text()
            h = digest(text)
            require(texts.setdefault(h, text) == text, "document hash")
            row.append(indices.setdefault(h, len(indices)))
        lookup.append(row)
    return texts, np.array(lookup, dtype=np.int32)


def scores(s):
    require(s.ndim == 2 and s.shape[1] == 64 and np.isfinite(s).all()
            and (np.diff(s, axis=1) <= 0).all(), "BM25 ranks")
    p = softmax(s, axis=1)
    gaps = np.c_[-np.diff(s, axis=1), -xlogy(p, p).sum(axis=1)]
    blocks = [s, gaps]
    for k in POS:
        a = s[:, :k]
        rank = np.arange(k, dtype=float) - (k-1)/2
        slope = (a @ rank)/(rank @ rank) if k > 1 else np.zeros(len(s))
        blocks.extend([a.mean(1), a.std(1), slope])
    return np.column_stack(blocks), np.c_[s[:, 0], gaps]


def corpus(df, n):
    if not len(df):
        return np.zeros(6)
    arr = np.asarray(df, dtype=np.float64)
    require((arr >= 0).all() and (arr <= n).all(), "df range")
    idf = np.log((n+1)/(arr+1))+1
    return np.array([len(arr), (arr == 0).mean(), idf.mean(), idf.std(), idf.min(), idf.max()])


def semantic(q, h):
    a = h @ q
    result = []
    for k in POS:
        b = a[:k]
        result.extend([b.max(), b.mean(), b.std(), b.min(), np.sort(b)[-3:].mean(), b[0]-b.max()])
    return result


EXCLUDE = frozenset(STOP)


def terms(text):
    return [t for t in re.findall("[a-z0-9]+", unicodedata.normalize("NFKC", text).casefold())
            if (len(t) >= 3 or t.isdigit()) and t not in EXCLUDE]


def structure(question, passages, h):
    t = set(terms(question))
    denominator = max(1, len(t))
    titles = [set(terms(p.title)) for p in passages]
    words = [a | set(terms(p.body)) for a, p in zip(titles, passages)]
    extra = [a - t for a in titles]
    hits = [bool(t & v) for v in words]
    sim = h @ h.T
    np.fill_diagonal(sim, -np.inf)
    all_title, all_words, articles = set(), set(), set()
    result = []
    best = prev = cross = bridge = 0
    for i, p in enumerate(passages):
        all_title.update(titles[i])
        all_words.update(words[i])
        articles.add(p.article)
        best = max(best, len(t & words[i])/denominator)
        for j in range(i):
            if p.article != passages[j].article:
                cross += 1
                if hits[i] and hits[j] and (not extra[i].isdisjoint(words[j]) or
                                             not extra[j].isdisjoint(words[i])):
                    bridge += 1
        k = i+1
        if k in POS:
            cov = len(all_words & t)/denominator
            s = sim[:k, :k]
            result.extend([len(all_title & t)/denominator, cov, cov-prev, cov-best, len(articles)/k,
                           s[np.triu_indices(k, 1)].mean() if k > 1 else 0.,
                           s.max(axis=1).mean() if k > 1 else 0., bridge/cross if cross else 0.])
            prev = cov
    return result


def validate(blocks, n):
    for name, x in blocks.items():
        require(x.shape == (n, len(COLUMNS[name])) and x.dtype == np.float64
                and np.isfinite(x).all(), f"feature block {name}")


def timings(seconds, times):
    return dict(seconds=seconds, samples=len(times), p50_ms=float(np.percentile(times, 50)*1000),
                p95_ms=float(np.percentile(times, 95)*1000))


def basic(work):
    root = work/"features"
    lock = root/"basic.json"
    code = implementation("config.py", "features.py")
    if lock.exists():
        info = sealed(lock)
        require(info["implementation"] == code, "basic code")
        verify(root/"basic.npz", info["sha256"])
        return
    start, begin = stamp(), perf_counter()
    items, q, length, n_ids = sources(work)
    loaded = perf_counter()-begin
    texts, lookup = documents(items)
    s = np.array([[p.score for p in hits] for _, hits in items.values()], dtype=np.float64)
    now = perf_counter()
    r, r65 = scores(s)
    elapsed = perf_counter()-now
    error = float(abs(r65-retrieval(s)).max())
    require(error < 1e-12, "legacy R65")
    validate(dict(Q=q, R=r, R65=r65), len(q))
    path = root/"basic.npz"
    savez(path, keys=np.array(list(items)), Q=q, R=r, R65=r65, length=length, docs=lookup,
          text_sha=np.array(list(texts)))
    seal(lock, dict(implementation=code, sha256=sha(path), positions=lookup.size, unique_ids=n_ids,
                    unique_texts=len(texts), hits=lookup.size-len(texts), start=start, end=stamp(),
                    load_s=loaded, R_s=elapsed, max_r65_error=error, peak_mib=rss(),
                    total_s=perf_counter()-begin))
    print("Q/R/R65 built", len(items), "unique passages", n_ids, "unique texts", len(texts))


def dense(work):
    from .encode import assemble
    root = work/"features"
    lock = root/"dense.json"
    code = implementation("config.py", "features.py", "encode.py")
    if lock.exists():
        info = sealed(lock)
        require(info["implementation"] == code, "dense code")
        verify(root/"dense.npz", info["sha256"])
        return
    start = stamp()
    items, q, _, _ = sources(work)
    with np.load(root/"basic.npz") as b:
        require(np.array_equal(b["keys"], list(items)) and np.array_equal(b["Q"], q), "dense keys")
        doc_vectors = assemble(work, b["text_sha"])
        lookup = b["docs"]
    d, s, d_t, s_t = [], [], [], []
    for i, (text, passages) in enumerate(items.values()):
        h = doc_vectors[lookup[i]].astype(np.float64)
        t = perf_counter()
        d.append(semantic(q[i], h))
        d_t.append(perf_counter()-t)
        t = perf_counter()
        s.append(structure(text, passages, h))
        s_t.append(perf_counter()-t)
    blocks = dict(D=np.array(d), S=np.array(s))
    validate(blocks, len(items))
    path = root/"dense.npz"
    savez(path, keys=np.array(list(items)), **blocks)
    seal(lock, dict(implementation=code, sha256=sha(path), start=start, end=stamp(), peak_mib=rss(),
                    D=timings(sum(d_t), d_t), S=timings(sum(s_t), s_t)))
