"""Audit V6 original-order predictions and export the eight-budget report."""

import csv
import json
from collections import Counter, defaultdict
from statistics import mean

from ..adapters import chat_token_ids, prompt_messages
from ..evaluate import RETRYABLE_GENERATION, extract_answer, request_cost, score
from ..g1_retrieval import KS
from ..g1_samples import jsonl
from ..storage import export_json
from .formal_original import MATCH_FIELDS, PROBE_WORKERS, READER, read_json
from .prompt_compare import metrics

LABELS = dict(frames="FRAMES-dev", hotpotqa="HotpotQA", musique="MuSiQue", nq="NQ", triviaqa="TriviaQA", all="全体")


def audit_probe(output, items, fields):
    probe = read_json(output / "concurrency.json")
    keys = {tuple(key) for key in probe["keys"]}
    if (any(probe[name] != value for name, value in fields.items()) or len(keys) != 40 or not keys <= items.keys()
            or len({(key[0], key[-2]) for key in keys}) != 40 or tuple(probe["matched_fields"]) != MATCH_FIELDS):
        raise ValueError("Unexpected concurrency probe identity or sample")
    rounds = defaultdict(dict)
    for row in jsonl(output / "concurrency_predictions.jsonl"):
        number, key = row["probe_round"], tuple(row["key"])
        if key in rounds[number] or row["acc"] is None:
            raise ValueError("Duplicate or unscored concurrency probe")
        rounds[number][key] = row
    workers_to_test = (1, *PROBE_WORKERS)
    if set(rounds) != set(range(len(workers_to_test))):
        raise ValueError("Missing concurrency probe round")
    compatible = []
    serial_time = min(row["wall_seconds"] for row in probe["rounds"][:2])
    for index, (workers, recorded) in enumerate(zip(workers_to_test, probe["rounds"], strict=True)):
        rows = rounds[index]
        if set(rows) != keys or recorded["workers"] != workers or any(row["workers"] != workers for row in rows.values()):
            raise ValueError("Concurrency probe coverage differs across rounds")
        mismatches = {key for key, row in rows.items() if any(row[field] != rounds[0][key][field] for field in MATCH_FIELDS)}
        if mismatches != {tuple(key) for key in recorded["mismatches"]} or recorded["failed"]:
            raise ValueError("Concurrency probe summary differs from actual predictions")
        if index > 1 and not mismatches and recorded["wall_seconds"] < serial_time:
            compatible.append((recorded["wall_seconds"], workers))
    expected = min(compatible)[1] if compatible and not probe["rounds"][1]["mismatches"] else 1
    if probe["selected_workers"] != expected:
        raise ValueError("The recorded worker count did not pass the concurrency gate")
    return probe


def audit_prediction(row, item, tokenizer, settings, maximum):
    question, hits, context = item
    messages = prompt_messages(question["question"], hits)
    ids = chat_token_ids(tokenizer, messages)
    expected = dict(**context, reader=READER, prompt="v6", messages=messages,
                    prompt_token_ids=ids, prompt_tokens=len(ids))
    if not 0 < row["request_seconds"] or len(ids) + maximum > settings["context_limit"]:
        raise ValueError(f"Invalid input length or latency: {context}")
    if row["acc"] is None:
        if row["status"] not in RETRYABLE_GENERATION or row["em"] is not None or row["f1"] is not None:
            raise ValueError(f"Invalid unscored prediction: {context}")
    else:
        raw = row["raw_response"]
        choice, = raw["choices"]
        usage, finish = raw["usage"], choice["finish_reason"]
        answer = extract_answer(choice["text"]) if finish == "stop" else None
        quality = dict(acc=0, em=0, f1=0.0) if answer is None else score(answer, question["answers"])
        status = "truncated" if finish == "length" else ("format_error" if answer is None else "ok")
        completion = usage["completion_tokens"]
        if (raw["model"] != settings["model"] or finish not in ("stop", "length")
                or usage["prompt_tokens"] != len(ids) or type(completion) is not int or not 0 <= completion <= maximum
                or (finish == "length" and completion != maximum) or row["cached_input_tokens"] not in (None, 0)):
            raise ValueError(f"Invalid engine usage or response: {context}")
        expected.update(**quality, status=status, extracted_answer=answer, prediction=choice["text"],
                        finish_reason=finish, usage=usage, input_tokens=len(ids), engine_input_tokens=len(ids),
                        output_tokens=completion, token_check="match")
    if any(row[field] != value for field, value in expected.items()):
        raise ValueError(f"Input, output or scoring differs: {context}")


def group_metrics(rows, expected):
    inputs = [row["input_tokens"] for row in rows if row["acc"] is not None]
    return dict(expected=expected, missing=expected - len(rows), input_tokens=sum(inputs),
                mean_input_tokens=mean(inputs) if inputs else None, **metrics(rows))


def write_tables(output, groups, summary, probe):
    if not summary["complete"]:
        return
    with (output / "quality_cost.csv").open("w", encoding="utf-8", newline="") as handle:
        columns = tuple(key for key in groups[0] if key != "status_counts")
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(groups)
    lines = [
        "# V6 正式 Reader 原序基线", "",
        f"运行 `{summary['run_id']}`，配置指纹 `{summary['config_id']}`。",
        f"冻结的五个数据集各 200 题，八档共 {summary['scored']:,} 条。"
        f"复用 {summary['reused']} 条已审计 V6，新增 {summary['new']:,} 条主观测。",
        "", "Acc、EM、F1 沿用严格末行提取后的字符串评分，格式错误和达到生成上限计零分。"
        "拒答按原对照的字面规则，以有效提取答案为分母。截断率以该格已评分观测为分母。"
        "FRAMES-dev 保留完整预测，供 Judge 协议冻结后重评分。",
        "", "输入和输出为每条观测均值，延迟为客户端请求往返时间。"
        "各格延迟包含实际发生的历史复用和本轮采集，CSV 提供 token 合计和精确分母。", "",
        "| 数据集 | k | 分母 | Acc | EM | F1 | 平均输入 token | 平均输出 token | 拒答 n/N（率） | 截断 n/N（率） | 延迟均值/P50/P95（秒） |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in groups:
        refusal = f"{row['refusal_rate']:.1%}" if row["refusal_rate"] is not None else "—"
        latency = "/".join(f"{row[field]:.2f}" if row[field] is not None else "—"
                           for field in ("mean_request_seconds", "p50_request_seconds", "p95_request_seconds"))
        lines.append(
            f"| {LABELS[row['dataset']]} | {row['k']} | {row['scored']} | {row['acc']:.1%} | {row['em']:.1%} | "
            f"{row['f1']:.1%} | {row['mean_input_tokens']:,.1f} | {row['mean_output_tokens']:,.1f} | "
            f"{row['refusals']}/{row['parseable_answers']}（{refusal}） | "
            f"{row['truncated']}/{row['scored']}（{row['truncation_rate']:.1%}） | "
            f"{latency} |"
        )
    lines.extend(["", "## 并发一致性与吞吐", "",
                  "40 个固定输入覆盖五个数据集与八档。比较逐字全文、最终答案、结束原因、评分、状态和 token 计数。"
                  f"主批次使用并发 {probe['selected_workers']}。",
                  "", "| 轮次 | 并发 | 耗时（秒） | 请求/秒 | 与首轮串行不同 |",
                  "| ---: | ---: | ---: | ---: | ---: |"])
    for index, row in enumerate(probe["rounds"], 1):
        lines.append(f"| {index} | {row['workers']} | {row['wall_seconds']:.2f} | "
                     f"{row['requests_per_second']:.3f} | {len(row['mismatches'])}/40 |")
    attempts = summary["new_request_cost"]
    lines.extend(["", f"新增主批次共 {summary['new_attempts']:,} 次尝试，"
                  f"请求活跃时段并集为 {attempts['active_request_seconds'] / 60:.2f} 分钟，"
                  f"吞吐为 {attempts['requests_per_active_second']:.3f} 请求/秒。", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def report(output, journal, manifest, questions, retrieval, items, reused, tokenizer):
    if journal.db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
        raise ValueError("Formal V6 journal integrity check failed")
    fields = {name: manifest[name] for name in ("run_id", "config_id")}
    if read_json(output / "manifest.json") != manifest:
        raise ValueError("Exported manifest differs from the journal")
    for path, expected in (("questions.jsonl", questions), ("retrieval.jsonl", retrieval),
                           ("contexts.jsonl", [item[2] for item in items.values()])):
        if list(jsonl(output / path)) != expected:
            raise ValueError(f"Exported {path} differs from frozen inputs")
    probe = audit_probe(output, items, fields)
    generation = manifest["config"]["generation"]
    settings = generation["readers"][READER]
    maximum = generation["decode"]["max_tokens"]
    final = {}
    attempts = []
    columns = ("acc", "em", "f1", "status", "extracted_answer", "input_tokens", "output_tokens",
               "request_started_at", "request_seconds", "observation_source", "workers")
    for encoded, attempt, record in journal.db.execute(
            "SELECT key, attempt, record FROM attempts WHERE kind='prediction' ORDER BY key, attempt"):
        key, row = tuple(json.loads(encoded)), json.loads(record)
        if key not in items or (key in final and final[key]["acc"] is not None):
            raise ValueError(f"Unexpected or repeated terminal prediction: {key}")
        if any(row[name] != value for name, value in fields.items()):
            raise ValueError(f"Prediction manifest identity differs: {key}")
        if key in reused:
            original = reused[key]
            origin = {name: original[name] for name in ("run_id", "config_id", "attempt")}
            if attempt != 1 or row != original | fields | dict(observation_source="historical", origin=origin, workers=1):
                raise ValueError(f"Imported prediction differs from the historical source: {key}")
        elif row["observation_source"] != "new" or row["workers"] != probe["selected_workers"]:
            raise ValueError(f"Unexpected active Reader schedule: {key}")
        audit_prediction(row, items[key], tokenizer, settings, maximum)
        final[key] = {column: row[column] for column in columns}
        if key not in reused:
            attempts.append(final[key])
    if not reused.keys() <= final.keys():
        raise ValueError("Missing imported V6 predictions")

    def latest_rows():
        for attempt, record in journal.db.execute(
            "SELECT attempt, record FROM attempts WHERE (kind, key, attempt) IN "
            "(SELECT kind, key, max(attempt) FROM attempts WHERE kind='prediction' GROUP BY kind, key) ORDER BY key"
        ):
            yield dict(json.loads(record), attempt=attempt)

    export_json(output / "predictions.jsonl", latest_rows(), lines=True)
    datasets = sorted({q["dataset"] for q in questions})
    groups = []
    for dataset in (*datasets, "all"):
        for k in KS:
            rows = [row for key, row in final.items() if key[-2] == k and (dataset == "all" or key[0] == dataset)]
            expected = len(questions) if dataset == "all" else sum(q["dataset"] == dataset for q in questions)
            groups.append(dict(dataset=dataset, k=k, **group_metrics(rows, expected)))
    scored = sum(row["acc"] is not None for row in final.values())
    overall = group_metrics(list(final.values()), len(items))
    summary = dict(**fields, complete=scored == len(items), questions=len(questions), reused=len(reused),
                   new=scored - len(reused), new_attempts=len(attempts), new_request_cost=request_cost(attempts),
                   selected_workers=probe["selected_workers"],
                   latency_by_source={source: metrics([row for row in final.values() if row["observation_source"] == source])
                                      for source in ("historical", "new")},
                   groups=groups, **overall)
    export_json(output / "summary.json", summary)
    write_tables(output, groups, summary, probe)
    print(f"Audited {scored}/{len(items)} scored predictions, {len(reused)} historical, "
          f"{len(attempts)} new attempts, final status {dict(Counter(row['status'] for row in final.values()))}")
    return summary["complete"]
