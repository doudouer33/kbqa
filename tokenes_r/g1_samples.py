"""Freeze the G1 train/FRAMES-dev questions with their original annotations."""

import argparse
import ast
import csv
import gzip
import json
import random
import re
from collections import Counter
from pathlib import Path

from .data import question_key, sample_train
from .frames_gate0 import article_key, sha256, source_rows, split_manifest
from .storage import export_json


SEED = 42
COUNT = 200
DPR = "https://dl.fbaipublicfiles.com/dpr/data/retriever/"
HOT_P3_SHA = "7cd3dca8b45493ff511bf63f8816f35588cdeff541ac1ecc928b55c479656ce0"


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream)


def question(dataset, qid, prompt, answers, **fields):
    if not prompt.strip() or not answers or any(not isinstance(a, str) or not a.strip() for a in answers):
        raise ValueError(f"Invalid question or answer in {dataset}/{qid}")
    return dict(dataset=dataset, split="dev" if dataset == "frames" else "train",
                qid=str(qid), question=prompt, answers=answers, gold_titles=None) | fields


def pick(questions, *, numeric_ids=False):
    by_id = {q["qid"]: q for q in questions}
    if len(by_id) != len(questions):
        raise ValueError("Duplicate source qids")
    ids = sorted(by_id, key=int) if numeric_ids else sorted(by_id)
    return [by_id[qid] for qid in random.Random(SEED).sample(ids, COUNT)]


def dpr_questions(path, dataset, expected):
    open_file = gzip.open if path.suffix == ".gz" else open
    with open_file(path, "rt", encoding="utf-8", newline="") as stream:
        questions = [question(dataset, i, prompt, ast.literal_eval(answers))
                     for i, (prompt, answers) in enumerate(csv.reader(stream, delimiter="\t"))]
    if len(questions) != expected:
        raise ValueError(f"Unexpected DPR train count in {path}")
    return pick(questions, numeric_ids=True)


def musique_questions(path):
    questions = []
    for row in jsonl(path):
        supports = {p["idx"]: p["title"] for p in row["paragraphs"] if p["is_supporting"]}
        decomposition = {part["paragraph_support_idx"] for part in row["question_decomposition"]}
        if not row["answerable"] or not supports or supports.keys() != decomposition or not all(supports.values()):
            raise ValueError(f"Invalid MuSiQue evidence for {row['id']}")
        questions.append(question("musique", row["id"], row["question"],
                                  list(dict.fromkeys([row["answer"], *row["answer_aliases"]])),
                                  gold_titles=list(dict.fromkeys(supports.values())),
                                  gold_paragraph_indices=list(supports)))
    if len(questions) != 19_938:
        raise ValueError("Expected 19,938 MuSiQue-Answerable train records")
    return pick(questions)


def frames_questions(path, split_path):
    split = json.loads(split_path.read_text())
    if split != split_manifest(range(824)):
        raise ValueError("FRAMES dev and held-out IDs differ from the frozen split")
    dev = set(split["dev_ids"])
    by_id = {}
    for qid, row in source_rows(path):
        if qid not in dev:
            continue
        links = [url for value in ast.literal_eval(row["wiki_links"])
                 for url in re.split(r",\s+(?=https?://)", value)]
        numbered = [v for k, v in row.items() if k.startswith("wikipedia_link_") and v]
        if {article_key(url) for url in links} != {article_key(url) for url in numbered} or not links:
            raise ValueError(f"FRAMES evidence fields differ for {qid}")
        if qid in by_id:
            raise ValueError(f"Duplicate dev ID {qid}")
        by_id[qid] = question("frames", qid, row["Prompt"], [row["Answer"]],
                              gold_titles=[title for _, title in dict.fromkeys(map(article_key, links))],
                              gold_links=links, reasoning_types=row["reasoning_types"].split("|"))
    return [by_id[qid] for qid in split["dev_ids"]]


def freeze(args):
    hotpot = list(jsonl(args.p3))
    hot_source, hot_sample = sample_train(args.hotpot, COUNT, SEED)
    if sha256(args.p3) != HOT_P3_SHA or hotpot != hot_sample or hot_source["source_count"] != 90_447:
        raise ValueError("P3 questions differ from the original HotpotQA train sample")
    if any(len(q["gold_titles"]) != 2 for q in hotpot):
        raise ValueError("Expected two distinct HotpotQA supporting article titles")

    datasets = {
        "nq": (args.nq, DPR + args.nq.name, 79_168, dpr_questions(args.nq, "nq", 79_168)),
        "triviaqa": (args.trivia, DPR + args.trivia.name, 78_785, dpr_questions(args.trivia, "triviaqa", 78_785)),
        "hotpotqa": (args.hotpot, "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_train_v1.1.json",
                     90_447, hotpot),
        "musique": (args.musique, "https://github.com/stonybrooknlp/musique#data",
                    19_938, musique_questions(args.musique)),
        "frames": (args.frames, "google/frames-benchmark/test.tsv@58d9fb6330f3ab1316d1eca12e5e8ef23dcc22ef",
                   824, frames_questions(args.frames, args.split)),
    }
    questions = []
    sources = {}
    for dataset, (path, origin, size, sample) in datasets.items():
        questions.extend(sample)
        sources[dataset] = dict(path=str(path), origin=origin, sha256=sha256(path), source_count=size,
                                split=sample[0]["split"], qids=[q["qid"] for q in sample],
                                duplicate_sample_prompts=COUNT - len({q["question"] for q in sample}))
    if len({question_key(q) for q in questions}) != 1000 or Counter(q["dataset"] for q in questions) != dict.fromkeys(datasets, COUNT):
        raise ValueError("Expected five fixed sets of 200 questions")
    args.output.mkdir(parents=True, exist_ok=True)
    questions_path = args.output / "questions.jsonl"
    manifest_path = args.output / "samples.json"
    if questions_path.exists() or manifest_path.exists():
        raise ValueError("The sample is already frozen in this directory")
    export_json(questions_path, questions, lines=True)
    export_json(manifest_path, dict(seed=SEED, sources=sources, questions_sha256=sha256(questions_path),
                                   p3_questions_sha256=HOT_P3_SHA, frames_split_sha256=sha256(args.split)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("nq", "trivia", "hotpot", "musique", "frames", "split", "p3", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    freeze(parser.parse_args())


if __name__ == "__main__":
    main()
