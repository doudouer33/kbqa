"""Compare the two G1 snapshots on the same frozen questions and title rules."""

import argparse
import csv
import json
from pathlib import Path

from ..g1_retrieval import KS

METRICS = (
    "answer_hit_rate", "whole_token_answer_hit_rate", "evidence_micro",
    "evidence_macro", "any_evidence", "all_evidence",
)
LABELS = {"nq": "NQ", "triviaqa": "TriviaQA", "hotpotqa": "HotpotQA", "musique": "MuSiQue",
          "frames": "FRAMES-dev"}


def table(header, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in
                     [header, ["---"] * len(header), *rows])


def percent(value):
    return f"{100 * value:.2f}%"


def changes(old, new):
    return f"{percent(old)} → {percent(new)} ({100 * (new - old):+.2f})"


def compare(diagnostic):
    with (diagnostic / "summary.json").open() as stream:
        new = json.load(stream)
    with (diagnostic / "20231101.en-direct/summary.json").open() as stream:
        old = json.load(stream)
    if (old["inputs"]["questions_sha256"] != new["inputs"]["questions_sha256"]
            or old["questions"] != new["questions"] or new["questions"] != 1000
            or old["budget_grid"] != new["budget_grid"] or new["budget_grid"] != list(KS)):
        raise ValueError("Both recalls must use the same 1,000 questions and eight prefixes")
    old_data, new_data = old["datasets"], new["datasets"]
    rows = []
    for dataset in LABELS:
        for k in KS:
            before = old_data[dataset]["curve"][str(k)]
            after = new_data[dataset]["curve"][str(k)]
            for denominator in ("questions", "answer_questions", "evidence_questions", "total_evidence"):
                if before[denominator] != after[denominator]:
                    raise ValueError(f"Different {denominator} for {dataset} at k={k}")
            for metric in METRICS:
                rows.append(dict(dataset=dataset, k=k, metric=metric, old_rate=before[metric],
                                 tfds_rate=after[metric], delta_pp=100 * (after[metric] - before[metric]),
                                 questions=after["questions"], answer_questions=after["answer_questions"],
                                 total_evidence=after["total_evidence"]))
    with (diagnostic / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    report = [
        "# G1 官方 TFDS 20230601.en 固定前缀诊断",
        "四个训练集和 FRAMES-dev 各 200 题。每题一次 Top-64 BM25 查询，八档取同一结果的前缀。"
        "旧列从旧索引的冻结检索缓存复算。两列均用旧 G1 的直接标题规则，保留同题去重后的原分母。"
        "历史报告另外采用过现行重定向、页 ID 和编码补正。",
        "## 快照文章覆盖",
    ]
    snapshots = []
    for dataset in ("hotpotqa", "musique", "frames"):
        before = old_data[dataset]["snapshot"]
        after = new_data[dataset]["snapshot"]
        snapshots.append([LABELS[dataset], f"{before['distinct_available']}/{before['distinct_total']}",
                          f"{after['distinct_available']}/{after['distinct_total']}",
                          f"{100 * (after['distinct_coverage'] - before['distinct_coverage']):+.2f}",
                          f"{before['occurrence_available']}/{before['occurrence_total']}",
                          f"{after['occurrence_available']}/{after['occurrence_total']}",
                          f"{before['questions_full']} → {after['questions_full']}",
                          f"{before['questions_zero']} → {after['questions_zero']}"])
    report.append(table(["数据集", "旧唯一覆盖", "新唯一覆盖", "变化（百分点）", "旧标注次数",
                         "新标注次数", "全覆盖题数", "零覆盖题数"], snapshots))
    summaries = {
        "answer_hit_rate": "答案子串命中率", "whole_token_answer_hit_rate": "完整词序列答案命中率",
        "evidence_micro": "证据召回微平均", "evidence_macro": "证据召回宏平均",
        "any_evidence": "至少一项证据率", "all_evidence": "全部证据率",
    }
    for metric, label in summaries.items():
        report.append(f"## {label}")
        report.append("每格依次为旧值、新值及变化百分点。")
        report.append(table(["数据集", *(str(k) for k in KS), "旧 16→64（百分点）", "新 16→64（百分点）",
                             "收益变化（百分点）"], [
            [label, *(changes(old_data[dataset]["curve"][str(k)][metric], new_data[dataset]["curve"][str(k)][metric])
                      for k in KS),
             f"{old_data[dataset]['delta_16_64_pp'][metric]:+.2f}",
             f"{new_data[dataset]['delta_16_64_pp'][metric]:+.2f}",
             f"{new_data[dataset]['delta_16_64_pp'][metric] - old_data[dataset]['delta_16_64_pp'][metric]:+.2f}"]
            for dataset, label in LABELS.items()
        ]))

    report += [
        "## 时效性筛查",
        "沿用旧 G1 的筛查规则，标记题面含 2024–2026 明示年份或时效词的题。"
        "2023 年 6 月后的同年事件也可能受到快照截止日期影响。筛查并不确认错因，每道题仍计入原分母。",
        table(["数据集", "标记题数", "旧 k=64 标准答案未命中", "新 k=64 标准答案未命中"], [
            [label, new_data[dataset]["time_flagged"], old_data[dataset]["time_flagged_top64_answer_misses"],
             new_data[dataset]["time_flagged_top64_answer_misses"]] for dataset, label in LABELS.items()
        ]),
        "NQ 与 TriviaQA 以答案子串命中作为证据代理。其余三组按文章标注次数计算微平均，"
        "包含快照缺页和无法解析的标注。答案命中测量的是段落正文中的标准答案字面匹配。",
    ]
    (diagnostic / "comparison.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostic", type=Path)
    compare(parser.parse_args().diagnostic)
