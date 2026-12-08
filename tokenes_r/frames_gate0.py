"""Freeze the project FRAMES split and run the dev-only article-count probe."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import re
from unicodedata import normalize
from urllib.parse import parse_qs, unquote, urlsplit


REVISION = "58d9fb6330f3ab1316d1eca12e5e8ef23dcc22ef"
SOURCE_SHA256 = "4255093c93b595b5b04c7c8dde290b48ec87d72ca0fb0b760d9dd02740d669ff"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_FILES = {
    "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
    "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "tokenizer_config.json": "acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}
SEED = 42
THRESHOLD = 0.3


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_rows(path):
    if sha256(path) != SOURCE_SHA256:
        raise ValueError("FRAMES TSV checksum differs from the frozen source")
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        header = next(reader)
        if header[0] != "" or not {"Prompt", "wiki_links", "reasoning_types"} <= set(header):
            raise ValueError("Unexpected FRAMES TSV header")
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"Unexpected column count on physical line {reader.line_num}")
            yield int(row[0]), dict(zip(header[1:], row[1:], strict=True))


def shuffled_folds(sorted_ids):
    ids = list(sorted_ids)
    random.Random(SEED).shuffle(ids)
    size, extra = divmod(len(ids), 5)
    boundaries = [position * size + min(position, extra) for position in range(6)]
    return [sorted(ids[start:stop]) for start, stop in zip(boundaries[:-1], boundaries[1:])]


def split_manifest(ids):
    ids = sorted(ids)
    if ids != list(range(824)):
        raise ValueError("Expected the 824 distinct published FRAMES row IDs 0–823")
    dev = sorted(random.Random(SEED).sample(ids, 200))
    test = sorted(set(ids) - set(dev))
    return {
        "split": "tokenes-r-frames-v1",
        "source": "google/frames-benchmark/test.tsv",
        "official_split": "test",
        "revision": REVISION,
        "source_sha256": SOURCE_SHA256,
        "seed": SEED,
        "sampling": "Python random.Random(seed).sample over ascending integer row IDs",
        "folding": "fresh random.Random(seed).shuffle over ascending split IDs, balanced contiguous folds",
        "dev_ids": dev,
        "test_folds": shuffled_folds(test),
    }


def article_key(link):
    link = link.strip().rstrip(",").strip()
    parsed = urlsplit(link if "://" in link else f"https://{link}")
    host = parsed.netloc.lower().replace(".m.wikipedia.org", ".wikipedia.org")
    if host == "w.wiki" and parsed.path:
        return host, parsed.path
    if not host.endswith(".wikipedia.org"):
        raise ValueError(f"Unexpected FRAMES Wikipedia host: {host!r}")
    if parsed.path.startswith("/wiki/"):
        title = unquote(parsed.path.removeprefix("/wiki/"))
    elif parsed.path == "/w/index.php":
        query = parse_qs(parsed.query)
        if "search" in query:
            return host, f"/w/index.php?{parsed.query}"
        title = query.get("title", [""])[0]
    else:
        title = ""
    title = normalize("NFC", " ".join(title.replace("_", " ").split()))
    if not title:
        raise ValueError("Empty FRAMES article title")
    return host, title


def article_labels(row):
    links = ast.literal_eval(row["wiki_links"])
    if not isinstance(links, list) or len(links) < 2 or not all(isinstance(link, str) for link in links):
        raise ValueError("Expected a list of annotated article URLs")
    expanded = [article_key(url) for link in links for url in re.split(r",\s+(?=https?://)", link)]
    titles = set(expanded)
    return len(titles), len(expanded) - len(titles), len(expanded) - len(links)


def describe(counts):
    import numpy as np

    probabilities = [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]
    return {
        "n": len(counts),
        "mean": float(np.mean(counts)),
        "median": float(np.median(counts)),
        "quantiles_linear": dict(zip(map(str, probabilities), np.quantile(counts, probabilities).tolist())),
        "frequency": dict(sorted(Counter(counts).items())),
    }


def split_distributions(rows, groups):
    results = {}
    for split, ids in groups.items():
        tags = Counter()
        combinations = Counter()
        counts = []
        duplicate_urls = 0
        extra_urls = 0
        packed_questions = 0
        for qid in ids:
            row = rows[qid]
            count, duplicates, extra = article_labels(row)
            counts.append(count)
            duplicate_urls += duplicates
            extra_urls += extra
            packed_questions += bool(extra)
            reasoning = sorted({tag.strip() for tag in row["reasoning_types"].split("|") if tag.strip()})
            tags.update(reasoning)
            combinations[" | ".join(reasoning)] += 1
        results[split] = {
            "gold_articles": describe(counts),
            "duplicate_article_urls": duplicate_urls,
            "extra_urls_in_packed_annotations": extra_urls,
            "questions_with_packed_annotations": packed_questions,
            "reasoning_type_frequency": dict(sorted(tags.items())),
            "reasoning_combination_frequency": dict(sorted(combinations.items())),
        }
    return results


def encode_questions(questions, model_dir):
    import numpy as np
    import torch
    import torch.nn.functional as functional
    from transformers import AutoModel, AutoTokenizer

    for name, expected in MODEL_FILES.items():
        if sha256(model_dir / name) != expected:
            raise ValueError(f"MiniLM file differs from the frozen revision: {name}")
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True, use_safetensors=True).eval()
    batches = []
    with torch.inference_mode():
        for start in range(0, len(questions), 32):
            tokens = tokenizer(questions[start:start + 32], return_tensors="pt", padding=True,
                               truncation=True, max_length=256)
            hidden = model(**tokens).last_hidden_state
            mask = tokens.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            batches.append(functional.normalize(pooled, p=2, dim=1).numpy())
    return np.concatenate(batches).astype(np.float64)


def out_of_fold(embeddings, labels, folds):
    import numpy as np

    estimates = np.full(len(labels), np.nan)
    for holdout in folds:
        train = np.ones(len(labels), dtype=bool)
        train[holdout] = False
        x_train = embeddings[train]
        y_train = labels[train]
        x_mean, y_mean = x_train.mean(axis=0), y_train.mean()
        x_centered = x_train - x_mean
        # Dual form of ridge with alpha=1 and an unpenalized intercept.
        kernel = x_centered @ x_centered.T + np.eye(len(y_train))
        dual = np.linalg.solve(kernel, y_train - y_mean)
        estimates[holdout] = (embeddings[holdout] - x_mean) @ x_centered.T @ dual + y_mean
    if not np.isfinite(estimates).all():
        raise ValueError("Missing or nonfinite out-of-fold estimates")
    return estimates


def spearman_summary(labels, estimates):
    import numpy as np
    from scipy.stats import rankdata, spearmanr

    rho = float(spearmanr(labels, estimates).statistic)
    if not np.isfinite(rho):
        raise ValueError("Spearman correlation is undefined")
    samples = np.random.default_rng(SEED).integers(len(labels), size=(10000, len(labels)))
    a = rankdata(labels[samples], axis=1)
    b = rankdata(estimates[samples], axis=1)
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    denominator = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    valid = denominator > 0
    low, high = np.quantile((a[valid] * b[valid]).sum(1) / denominator[valid], [0.025, 0.975]).tolist()
    return {
        "spearman": rho,
        "confidence_interval_95": [low, high],
        "bootstrap_valid": int(valid.sum()),
        "threshold": THRESHOLD,
        "clears_threshold_with_ci": low > THRESHOLD,
    }


def write_new(path, payload):
    payload = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["freeze", "distributions", "diagnose"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()

    if args.mode == "freeze":
        write_new(args.manifest, split_manifest(qid for qid, _ in source_rows(args.source)))
        return

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest != split_manifest(qid for qid, _ in source_rows(args.source)):
        raise ValueError("Sample manifest differs from the frozen project split")
    if args.output is None or args.output.exists():
        parser.error("a new --output path is required")
    dev_ids = manifest["dev_ids"]
    if args.mode == "distributions":
        test_ids = sorted(qid for fold in manifest["test_folds"] for qid in fold)
        rows = {
            qid: {key: row[key] for key in ("wiki_links", "reasoning_types")}
            for qid, row in source_rows(args.source)
        }
        result = split_distributions(rows, {"FRAMES-dev": dev_ids, "FRAMES-test": test_ids})
        write_new(args.output, result)
        return

    if args.model_dir is None:
        parser.error("diagnose requires --model-dir with the pinned MiniLM snapshot")
    import numpy as np
    import scipy
    import torch
    import transformers

    selected = set(dev_ids)
    rows = {qid: (row["Prompt"], article_labels(row)[0])
            for qid, row in source_rows(args.source) if qid in selected}
    questions, counts = zip(*(rows[qid] for qid in dev_ids))
    labels = np.asarray(counts)
    vectors = encode_questions(list(questions), args.model_dir)
    positions = {qid: index for index, qid in enumerate(dev_ids)}
    folds = shuffled_folds(dev_ids)
    estimates = out_of_fold(vectors, labels, [[positions[qid] for qid in fold] for fold in folds])
    predictions = [
        {"qid": qid, "fold": fold, "gold_articles": counts[positions[qid]],
         "prediction": float(estimates[positions[qid]])}
        for fold, qids in enumerate(folds) for qid in qids
    ]
    result = {
        "manifest_sha256": sha256(args.manifest),
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "model_files_sha256": MODEL_FILES,
        "environment": {"numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__,
                        "transformers": transformers.__version__},
        "ridge_alpha": 1.0,
        "seed": SEED,
        "gold_articles": describe(counts),
        "metrics": spearman_summary(labels, estimates),
        "out_of_fold_predictions": sorted(predictions, key=lambda prediction: prediction["qid"]),
    }
    write_new(args.output, result)


if __name__ == "__main__":
    main()
