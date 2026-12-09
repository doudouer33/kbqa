"""Compute fixed-prefix retrieval diagnostics from the saved G1 cache."""

import argparse
import csv
import json
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

from .data import QUESTION_FIELDS, question_key
from .evaluate import normalize_answer
from .frames_gate0 import sha256
from .g1_coverage import gold_keys, title_key
from .g1_retrieval import KS, LIMIT, read_sample, validate_hits
from .g1_samples import jsonl
from .storage import export_json


TIME_HINT = re.compile(r"\b(?:curren(?:t|tly)|today|as of|latest|most recent|now|incumbent|this year|last year|so far)\b", re.I)
POST_SNAPSHOT_YEAR = re.compile(r"\b20(?:24|25|26)\b")


def first_match(passages, golds, *, bounded):
    if not golds:
        return None
    for rank, text in enumerate(passages, 1):
        haystack = f" {text} " if bounded else text
        if any((f" {gold} " if bounded else gold) in haystack for gold in golds):
            return rank
    return None


def per_question(q, record, articles):
    fields = dict(zip(QUESTION_FIELDS, question_key(q)))
    validate_hits(record["hits"])
    hits = record["hits"]
    passages = [normalize_answer(hit["text"]) for hit in hits]
    aliases = list(dict.fromkeys(map(normalize_answer, q["answers"])))
    golds = [alias for alias in aliases if alias]
    answer_rank = first_match(passages, golds, bounded=False)
    bounded_rank = first_match(passages, golds, bounded=True)
    evidence = []
    if q["gold_titles"]:
        first_ranks = {}
        for hit in hits:
            first_ranks.setdefault((title_key(hit["title"]), hit["article_id"]), hit["rank"])
        for host, title in gold_keys(q):
            article = articles[q["dataset"], host, title]
            snapshot = article.get("snapshot")
            rank = first_ranks.get((title_key(snapshot["title"]), snapshot["article_id"])) if snapshot else None
            evidence.append(dict(host=host, title_key=title, status=article["status"], snapshot=snapshot,
                                 first_rank=rank))
    prefixes = {}
    for k in KS:
        answer = bool(answer_rank and answer_rank <= k) if golds else None
        bounded = bool(bounded_rank and bounded_rank <= k) if golds else None
        if evidence:
            matched = sum(ev["first_rank"] is not None and ev["first_rank"] <= k for ev in evidence)
            total = len(evidence)
        else:
            matched = int(answer) if answer is not None else None
            total = 1 if answer is not None else 0
        prefixes[str(k)] = dict(answer_hit=answer, whole_token_answer_hit=bounded,
                                matched_evidence=matched, total_evidence=total)
    return dict(
        **fields, evidence_type="gold_articles" if evidence else "answer_proxy", evidence=evidence,
        answer_first_rank=answer_rank, whole_token_answer_first_rank=bounded_rank,
        empty_normalized_alias="" in aliases, scorable_answer=bool(golds),
        time_hints=sorted({m.group().lower() for m in TIME_HINT.finditer(q["question"])}),
        post_snapshot_years=sorted(set(POST_SNAPSHOT_YEAR.findall(q["question"]))), prefix=prefixes,
        distinct_texts_top8=len({h["text"] for h in hits[:8]}),
        distinct_texts_top64=len({h["text"] for h in hits}),
    )


def curve(rows, k):
    prefixes = [row["prefix"][str(k)] for row in rows]
    evidence = [p for p in prefixes if p["total_evidence"]]
    eligible = sum(p["answer_hit"] is not None for p in prefixes)
    answer_hits = sum(p["answer_hit"] is True for p in prefixes)
    token_hits = sum(p["whole_token_answer_hit"] is True for p in prefixes)
    matched = sum(p["matched_evidence"] for p in evidence)
    total = sum(p["total_evidence"] for p in evidence)
    any_count = sum(p["matched_evidence"] > 0 for p in evidence)
    full = sum(p["matched_evidence"] == p["total_evidence"] for p in evidence)
    return dict(
        k=k, questions=len(rows), answer_questions=eligible, answer_hits=answer_hits,
        answer_hit_rate=answer_hits / eligible if eligible else None, whole_token_answer_hits=token_hits,
        whole_token_answer_hit_rate=token_hits / eligible if eligible else None,
        evidence_questions=len(evidence), matched_evidence=matched, total_evidence=total,
        evidence_micro=matched / total if total else None,
        evidence_macro=sum(p["matched_evidence"] / p["total_evidence"] for p in evidence) / len(evidence),
        any_evidence_questions=any_count, any_evidence=any_count / len(evidence),
        all_evidence_questions=full, all_evidence=full / len(evidence),
    )


def coverage_distribution(rows):
    distribution = Counter()
    fractions = Counter()
    for row in rows:
        evidence = row["evidence"]
        covered = sum(item["snapshot"] is not None for item in evidence)
        distribution[f"{covered}/{len(evidence)}"] += 1
        fractions[str(Fraction(covered, len(evidence)))] += 1
    return dict(available_of_gold=dict(distribution), reduced_fractions=dict(fractions))


def summarize(rows, articles):
    by_dataset = {}
    for dataset in dict.fromkeys(row["dataset"] for row in rows):
        selected = [row for row in rows if row["dataset"] == dataset]
        rates = {str(k): curve(selected, k) for k in KS}
        start, end = rates["16"], rates["64"]
        evidence = [item for row in selected for item in row["evidence"]]
        gold = [article for (name, _, _), article in articles.items() if name == dataset]
        statuses = Counter(article["status"] for article in gold)
        available = sum(article.get("snapshot") is not None for article in gold)
        time_flagged = [row for row in selected if row["time_hints"] or row["post_snapshot_years"]]
        of_gold = None
        if evidence:
            available_occurrences = sum(item["snapshot"] is not None for item in evidence)
            of_gold = dict(
                distinct_total=len(gold), distinct_direct=statuses["direct"], distinct_available=available,
                distinct_coverage=available / len(gold), distinct_status_counts=dict(statuses),
                occurrence_total=len(evidence), occurrence_available=available_occurrences,
                occurrence_coverage=available_occurrences / len(evidence),
                top64_recall_of_available=end["matched_evidence"] / available_occurrences,
                questions_full=sum(all(item["snapshot"] is not None for item in row["evidence"]) for row in selected),
                questions_zero=sum(all(item["snapshot"] is None for item in row["evidence"]) for row in selected),
                **coverage_distribution(selected),
            )
        by_dataset[dataset] = dict(
            curve=rates, delta_16_64_pp={name: 100 * (end[name] - start[name]) for name in (
                "answer_hit_rate", "whole_token_answer_hit_rate", "evidence_micro", "evidence_macro", "any_evidence", "all_evidence",
            )},
            snapshot=of_gold, time_flagged=len(time_flagged),
            time_flagged_top64_answer_misses=sum(row["answer_first_rank"] is None for row in time_flagged),
            empty_normalized_aliases=sum(row["empty_normalized_alias"] for row in selected),
            duplicate_text_questions_top8=sum(row["distinct_texts_top8"] < 8 for row in selected),
            duplicate_text_questions_top64=sum(row["distinct_texts_top64"] < LIMIT for row in selected),
        )
    return by_dataset


def diagnose(args):
    sample, questions = read_sample(args.sample)
    manifest = json.loads((args.retrieval.parent / "manifest.json").read_text())
    article_manifest = json.loads((args.sample / "article_coverage_manifest.json").read_text())
    if manifest["config"]["questions_sha256"] != sample["questions_sha256"] or article_manifest["questions_sha256"] != sample["questions_sha256"]:
        raise ValueError("Diagnostics require matching frozen samples")
    article_path = args.sample / "article_coverage.jsonl"
    articles = {(a["dataset"], a["host"], a["title_key"]): a for a in jsonl(article_path)}
    rows = []
    counts = Counter()
    for q, record in zip(questions, jsonl(args.retrieval), strict=True):
        if question_key(q) != question_key(record) or record["config_id"] != manifest["config_id"] or record["status"] != "ok":
            raise ValueError(f"Missing or invalid retrieval for {question_key(q)}")
        rows.append(per_question(q, record, articles))
        counts[record["source"]] += 1
    result = summarize(rows, articles)
    export_json(args.sample / "per_question_coverage.jsonl", rows, lines=True)
    export_json(args.sample / "summary.json", dict(
        questions=len(rows), retrieval_sources=dict(counts), budget_grid=KS, datasets=result,
        frames_natural_coverage_threshold=0.90, frames_natural_coverage_met=result["frames"]["snapshot"]["distinct_coverage"] >= 0.90,
        gate_status="READER_QUALITY_NOT_RUN", inputs=dict(questions_sha256=sample["questions_sha256"],
            retrieval_sha256=sha256(args.retrieval), article_coverage_sha256=sha256(article_path)),
        source_sha256=sha256(Path(__file__)),
    ))
    csv_rows = [dict(dataset=dataset, **point) for dataset, stats in result.items() for point in stats["curve"].values()]
    with (args.sample / "curves.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--retrieval", type=Path, required=True)
    diagnose(parser.parse_args())


if __name__ == "__main__":
    main()
