"""Join the historical Scheme D sentence recall lower bounds by QID and k."""

from collections import Counter

import numpy as np

from common import CLASSES, PARENT, provenance, read_json, read_rows, require

METRIC = "Sentence Evidence Recall Lower Bound"
PRIOR_DATA = PARENT.parent / "hotpotqa_train_5000_bert/data"


def evidence_recall(spec, rows):
    # Columns use literal k indices, matching the parent's Cohort.
    values = np.full((len(rows), 16), np.nan)
    issues = {str(k): Counter() for k in CLASSES}
    diag = {"metric": METRIC, "by_k": {},
            "source_method": "Scheme D literal sentence matching on prompt-verified, rendered Reader contexts",
            "unknown_policy": "Uncertain sentences remain in the original denominator and contribute no hit."}
    indices = {row["qid"]: i for i, row in enumerate(rows)}
    try:
        prior = read_json(PRIOR_DATA / "metadata.json")
        report = read_json(spec.validation_report)
        require(prior["source_input_sha256"] == report["inputs"]["questions"]["sha256"], "Question source differs")
        curves_path = PRIOR_DATA / "curves.jsonl"
        digest = prior["artifacts_sha256"]["curves.jsonl"]
        matched = {}
        for row in read_rows(curves_path, digest):
            qid = row["question_id"]
            if qid in indices:
                require(qid not in matched, f"Duplicate evidence QID {qid}")
                matched[qid] = row
        diag["sources"] = {"metadata": provenance(PRIOR_DATA / "metadata.json"),
                           "curves": provenance(curves_path, digest),
                           "validated_contexts": {str(k): report["per_k"][str(k)]["contexts"] for k in CLASSES}}
    except (OSError, ValueError, KeyError, TypeError) as error:
        diag["source_error"] = str(error)
        for k in CLASSES:
            issues[str(k)]["Unverifiable evidence source"] = len(rows)
        return values, finalize(values, diag, issues, Counter())

    unknown = Counter()
    for k in CLASSES:
        key = str(k)
        try:
            if k == 0:
                # The parent report verified that the retriever, Reader context and prompt suffix were empty.
                require(report["per_k"]["0"]["context_count"] == report["question_count"], "Missing verified empty contexts")
            else:
                source = prior["source_outputs"][key]
                require(all(source[f"{name}_sha256"] == report["per_k"][key][name]["sha256"]
                            for name in ("complete", "prediction", "contexts")),
                        "Scheme D context, prediction or completion digest differs")
        except (KeyError, ValueError, TypeError) as error:
            issues[key][str(error)] = len(rows)
            continue
        for qid, i in indices.items():
            if qid not in matched:
                issues[key]["Missing evidence QID"] += 1
                continue
            prior_row, base = matched[qid], rows[i]
            try:
                require(prior_row["question_text"] == base["question"]
                        and [prior_row["gold_answer"]] == base["gold_answers"], "Question or gold answer differs")
                position = prior_row["k_values"].index(k or 1)
                evidence = prior_row["evidence_diagnostic"][position]
                total = evidence["sentence_total"]
                require(type(total) is int and total > 0, "Missing gold evidence denominator")
                if k:
                    current = base["results"][key]
                    require(all(prior_row[field][position] == current[metric] for field, metric in
                                (("f1_curve", "f1"), ("em_curve", "em"), ("token_cost_curve", "context_tokens"),
                                 ("predictions", "prediction"))), "Prior answer or token record differs")
                    hits, uncertain = evidence["sentence_hit"], evidence["sentence_unknown"]
                    recall = evidence["sentence_recall_lower"]
                    require(type(hits) is int and type(uncertain) is int and 0 <= hits <= total and
                            0 <= uncertain <= total - hits and prior_row["evidence_recall_curve"][position] == recall
                            and recall == hits / total, "Invalid or inconsistent sentence recall lower bound")
                else:
                    uncertain = len(prior["configuration"]["unavailable_supporting_facts"].get(qid, []))
                    require(total > uncertain and base["results"]["0"]["context_tokens"] == 0,
                            "Missing valid gold evidence or verified empty k=0 context")
                    recall = 0.0
                values[i, k] = recall
                unknown[key] += int(uncertain > 0)
            except (KeyError, IndexError, ValueError, TypeError) as error:
                issues[key][str(error)] += 1
    return values, finalize(values, diag, issues, unknown)


def finalize(values, diag, issues, unknown):
    for k in CLASSES:
        count = int(np.isfinite(values[:, k]).sum())
        diag["by_k"][str(k)] = {"valid_count": count, "missing_count": len(values) - count,
                               "valid_questions_with_unknown_gold_matches": unknown[str(k)],
                               "missing_reasons": dict(issues[str(k)])}
    return diag
