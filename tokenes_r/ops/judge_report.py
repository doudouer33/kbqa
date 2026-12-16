"""Render auditable V6 paired comparisons after all unique verdicts are present."""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .judge_analysis import (CELLS, DATASETS, GRID, NAMES, blind, cell, examples,
                             summarize_dataset, write_csv)
from .judge_audit import export
from .judge_inputs import encode, require, save


def pct(x):
    return "—" if x is None else f"{100*x:.2f}"


def delta(r):
    return f'{r["delta"]*100:+.2f} [{r["ci_low"]*100:+.2f}, {r["ci_high"]*100:+.2f}]'


def pair(r, left, right):
    return f"{pct(r.get(left))} / {pct(r.get(right))}"


def overview(groups, req):
    # Independent resampling within each dataset preserves the fixed mix of 200 questions each.
    rng = np.random.default_rng(42)
    reps = np.zeros(1000)
    counts = Counter()
    warnings = []
    for d, rows in groups.items():
        clusters = defaultdict(int)
        for r in rows:
            clusters[r["qid"]] += r["semantic_acc"]-r["string_acc"]
            counts[cell(r)] += 1
        reps += rng.choice([clusters[q] for q in sorted(clusters)], (1000, len(clusters))).sum(axis=1)
        flagged = [r for r in rows if r["judge_id"] and
                   re.match(r"^Insufficient information\b",
                            json.loads(req[r["judge_id"]]["messages"][1]["content"])["Predicted answer"], re.I)]
        accepted = [r for r in flagged if r["semantic_acc"]]
        warnings.append(dict(dataset=d, matched=len(flagged), accepted=len(accepted),
                             accepted_unique=len({r["judge_id"] for r in accepted}),
                             changed=sum(not r["string_acc"] for r in accepted),
                             total01=sum(cell(r) == "01" for r in rows)))
    n = sum(counts.values())
    lo, hi = np.percentile(reps/n, [2.5, 97.5])
    return dict(n=n, matrix=dict(counts), string_acc=(counts["10"]+counts["11"])/n,
                semantic_acc=(counts["01"]+counts["11"])/n, delta=(counts["01"]-counts["10"])/n,
                ci_low=float(lo), ci_high=float(hi), prefix_diagnostic=warnings)


def render(out, audit, stats, sample, cases, excerpts, summary):
    profile = json.loads((out / "input_profile.json").read_text())
    decision = json.loads((out / "concurrency.json").read_text())
    matrix = summary["matrix"]
    md = ["# V6 五数据集 14B Judge 重评分", "",
          "仅比较候选 Semantic Acc 与正式 String Acc。沿用训练试点与 FRAMES-dev，不更新正式协议、G0 判定或 G2 标签。"
          "同一 14B 兼任 Reader 与 Judge，可能有自评偏差。分歧方向仅指自动评分的变化，仍需独立人工校准。", "",
          "## 主要发现", "",
          f'同一批 {summary["n"]:,} 条预测，String Acc 为 **{pct(summary["string_acc"])}%**，'
          f'Semantic Acc 为 **{pct(summary["semantic_acc"])}%**，差值 **{delta(summary)}** 个百分点。'
          "总体区间按数据集分层，每层独立按问题整簇重采样。分组明细见 [指标表](V6_JUDGE_METRICS.csv)。全序差值在 MuSiQue 最大，TriviaQA 的区间包含零。", "",
          f'String 判错、Judge 判对 {matrix["01"]:,} 条，反方向 {matrix["10"]:,} 条。'
          f'两者都判错 {matrix["00"]:,} 条，都判对 {matrix["11"]:,} 条。'
          "这些差异同时包含别名、子串碰撞和 Judge 接受拒答等现象。提高的分数不能直接说明答案质量更高。", "",
          "## 信息不足回答的事后检查", "",
          "以不区分大小写的完整词组 “Insufficient information” 开头作窄范围筛查。"
          "下表按原观测计数，唯一输入列按 Judge 请求计数。这里只描述判定行为，未据此改分，也未把筛查结果当作人工评分。", "",
          "| 数据集 | 命中前缀 | 其中 TRUE | TRUE 唯一输入 | 其中 0→1 / 该组全部 0→1 |",
          "|---|---:|---:|---:|---:|"]
    for w in summary["prefix_diagnostic"]:
        md.append(f'| {NAMES[w["dataset"]]} | {w["matched"]} | {w["accepted"]} | {w["accepted_unique"]} '
                  f'| {w["changed"]} / {w["total01"]} |')
    md += ["", "例如 MuSiQue 有一道题要求给出年份，参考为 1976，预测只表示信息不足，原始 Judge 响应为 TRUE。"
           "同一请求在多个顺序中复用会放大此类判定对观测均值的影响。建议先做人工盲评，重点复核拒答、数值和完整性。", "",
           "## 去重与实际输入", "",
          "每组 200 题、8,800 个原始键。保留原问题、标准答案有序列表及提取答案的大小写和空白。"
          "按完整消息精确去重。空提取不送评，格式错误和截断两种指标均计零。"
          "token 包含系统提示、三个 JSON 字段和 chat template。分位数针对去重后的请求。", "",
          "| 数据集 | 格式错误 / 截断 | 送评前 / 去重后 | token 合计 | 均值 | 最小 / P50 / P95 / P99 / 最大 |",
          "|---|---:|---:|---:|---:|---:|"]
    for d in (*DATASETS, "all"):
        p = profile[d]
        t = p["unique"]
        dist = " / ".join(f"{t[k]:.1f}".removesuffix(".0") for k in ("min","p50","p95","p99","max"))
        md.append(f'| {NAMES.get(d,"合计")} | {p["status"].get("format_error",0)} / {p["status"].get("truncated",0)} '
                  f'| {p["before"]["n"]:,} / {t["n"]:,} | {t["total"]:,} | {t["mean"]:.2f} | {dist} |')
    md += ["", "## 稳定性与执行", "",
           "使用 Qwen2.5-14B-Instruct、vLLM 0.6.1.post1、温度 0、top_p 1、max_tokens 16。"
           "首次无约束诊断在三轮中各出现 10 次异常，保留记录，未进入主批次。跨机测试另有 10 次连接错误。最终运行在 A800 本机统一采用 guided_choice 限定 TRUE 和 FALSE，覆盖此前全部异常输入。"
           "仅接受正常结束的单词输出，检查每次返回的模型与 token 数。新运行重新执行十条冒烟测试和各档两轮独立诊断。", "",
           "跨机诊断两轮串行分别用时 49.00、53.39 秒，并发 2 用时 36.54、34.93 秒，均为 160/160 判定一致。"
           "并发 4 首轮用时 24.66 秒，有 1 条变化，第二轮发生连接故障。下表为最终 A800 本机回环测量。", "",
           "每轮同一批 160 个唯一输入，每组每档按原判定各选两条。对比首轮串行。"
           "候选两轮均须零差异且都快于两次串行，取较慢轮耗时最短的一档。引擎同时最多执行四个序列。", "",
           "| 客户端并发 | 各轮耗时（秒） | 各轮请求/秒 | 各轮不同判定数 |", "|---:|---:|---:|---:|"]
    for w in sorted({r["workers"] for r in decision["rounds"]}):
        trials = [r for r in decision["rounds"] if r["workers"] == w]
        md.append(f'| {w} | ' + " | ".join(" / ".join(f"{v:.2f}" for v in values) for values in
                  [[r["seconds"] for r in trials], [r["rps"] for r in trials]]) + " | " +
                  " / ".join(str(len(r["different"])) for r in trials) + " |")
    md += ["", "较高并发的六轮差异均对应同一条 TriviaQA 输入，参考为 Dutch auction，预测为 Price drop mechanism。串行和并发 2 的判定为 FALSE，另三档为 TRUE。"
           "对照首次无约束试跑和串行诊断中合法返回的 150 个不同输入，最终判定全部一致。这个子集不含异常输出，无法据此推断约束对其余输入的影响。", "",
           f'选择并发 **{decision["workers"]}**，按两轮合并 {decision["rps"]:.2f} 请求/秒，'
           f'预计主批次 {decision["expected_seconds"]/60:.2f} 分钟。'
           f'实际主批次从首个成功请求发起至最后一个完成共 {audit["main_seconds"]/60:.2f} 分钟'
           f'（{audit["main_rps"]:.2f} 请求/秒，不含窗口切换与诊断）。'
           f'引擎报告输入 {audit["main_prompt_tokens"]:,}、输出 {audit["main_completion_tokens"]:,} token。'
           f'最终运行含诊断的异常尝试 {audit["abnormal_attempts"]} 次，未决 0。主批次与串行探针有 '
           f'{len(audit["main_vs_serial"])}/160 个判定不同。', "",
           "## 按问题配对比较", "",
           "各组全序合计按原始观测加权，每题 44 条。每个 k 的两种评分取同一组观测。"
           "差值为 Semantic 减 String（百分点），方括号为题级配对 bootstrap 双侧 95% 百分位区间。"
           "按组以 seed 42 有放回抽取 200 题，重复 1,000 次，同一道题的所有预算、顺序与两种评分共同抽取。"
           "区间逐项报告，未校正多重比较。所有比例以 % 显示。", "",
           "| 数据集 | String | Semantic | 差值 [95% CI] | EM / F1 | 0→1 / 1→0 占全部 |",
           "|---|---:|---:|---:|---:|---:|"]
    for r in stats:
        if r["scope"] == "all_orders" and r["k"] == "all":
            md.append(f'| {NAMES[r["dataset"]]} | {pct(r["string_acc"])} | {pct(r["semantic_acc"])} '
                      f'| {delta(r)} | {pair(r,"em","f1")} | {pair(r,"share01","share10")} |')
    md += ["", "![各预算配对差与置信区间](V6_JUDGE_DELTA.png)", "",
           "![原序质量与成本](V6_JUDGE_COST.png)", "",
           "成本取 order_id=0 的实际 Reader 输入 token 均值。Judge 成本仅用于离线评价。"
           "翻转指同题同预算出现过 0 和 1，分母为该档 200 题。k=2 有两序，k≥4 有八序，k=0、1 无扰动。"
           "不同顺序数的翻转机会不同。矩阵依次为 00、01、10、11，第一位为 String，第二位为 Semantic。"
           "两种分歧先报占全部观测的比例，再分别以 String=0 和 String=1 为分母。", ""]
    for d in DATASETS:
        md += ["## "+NAMES[d], "",
               "| k | n | String / Semantic | 差值 [95% CI] | EM / F1 | 00 / 01 / 10 / 11 | 01 / 10 占全部 | 01 / 10 条件比例 | 翻转旧 / 新 |",
               "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in stats:
            if r["scope"] == "all_orders" and r["dataset"] == d and r["k"] != "all":
                matrix = " / ".join(str(r["n"+c]) for c in CELLS)
                md.append(f'| {r["k"]} | {r["n"]} | {pair(r,"string_acc","semantic_acc")} | {delta(r)} '
                          f'| {pair(r,"em","f1")} | {matrix} | {pair(r,"share01","share10")} '
                          f'| {pair(r,"given0","given1")} | {pair(r,"string_acc_flip_rate","semantic_acc_flip_rate")} |')
        md += ["", "BM25 原序每档 200 条。", "",
               "| k | Reader token | String / Semantic | 差值 [95% CI] | EM / F1 |",
               "|---:|---:|---:|---:|---:|"]
        for r in stats:
            if r["scope"] == "bm25" and r["dataset"] == d and r["k"] != "all":
                md.append(f'| {r["k"]} | {r["reader_tokens"]:.1f} | {pair(r,"string_acc","semantic_acc")} '
                          f'| {delta(r)} | {pair(r,"em","f1")} |')
        md.append("")
    md += ["## G0 四序子集", "",
           "HotpotQA k=8 单取原序与前三个扰动，共 800 条。该子集与上方八序统计的顺序数不同。", ""]
    for name, key in [("String", "string_acc"), ("Semantic", "semantic_acc")]:
        group = [r for r in audit["g0"] if r["metric"] == key][0]
        md.append(f'- {name} 在 200 道题中翻转 {group["flips"]} 道（{group["flips"]/2:.1f}%），'
                  f'原序答对 {group["original"]}/200，扰动答对 {group["perturbed"]}/600。')
    md += ["", "## 分歧样例与盲评", "",
           "每个数据集、预算及方向取该格出现次数最多的完全相同 Judge 输入，并列取最小 SHA-256。"
           f'共有 {len(cases)} 个非空格，完整问题、参考列表、预测及键见运行目录 examples.md 和 examples.jsonl。'
           "没有对应分歧的格不选样。", "",
           "盲评仅从可提取的答案中抽样。各组以 seed 42 打乱候选，八档各给四种组合三个名额，"
           "前四档依次给 00、01、10、11 增加一个名额。用二分图匹配分配互异题，缺额只放宽对应预算的评分组合。"
           "五组合并后再打乱，评审表仅含匿名编号、三字段和空白评分栏。样本有意覆盖分歧，不能直接估计总体误判率。", "",
           "| 数据集 | 互异题 | 00 / 01 / 10 / 11 | k=0 / 1 / 2 / 4 / 8 / 16 / 32 / 64 |", "|---|---:|---:|---:|"]
    for d in DATASETS:
        group = [r for r in sample if r["dataset"] == d]
        counts, budgets = Counter(map(cell, group)), Counter(r["k"] for r in group)
        md.append(f'| {NAMES[d]} | {len(set(r["qid"] for r in group))} | ' +
                  " / ".join(str(counts[c]) for c in CELLS)+" | "+" / ".join(str(budgets[k]) for k in GRID)+" |")
    md += ["", "## 分歧摘录", "",
           "以下按数据集和方向各选一例，排除本轮盲评的全部题目。优先选择在同一档重复出现次数多的预测，并列取哈希最小者。"
           "问题与参考列表完整保留，分歧本身不代表某套评分正确。", ""]
    for d in DATASETS:
        for c in ("01", "10"):
            available = [r for r in excerpts if r["dataset"] == d and r["direction"] == c]
            if not available:
                continue
            r = min(available, key=lambda r: (-r["frequency"], r["judge_id"]))
            md += [f'**{NAMES[d]} · {c[0]}→{c[1]} · k={r["k"]} · QID {r["qid"]} · order {r["order_id"]}**', ""]
            for field, title in zip(("Question", "Reference answer(s)", "Predicted answer"),
                                    ("问题", "标准答案", "预测")):
                md += [f'- {title}　' + encode(r[field]).replace("<", "&lt;").replace(">", "&gt;")]
            md.append("")
    md += ["复核命令、逐条文件与盲评操作见 [运行说明](../../docs/runbooks/JUDGE_RUNBOOK.md)。"]
    (out / "V6_JUDGE_RESULTS.md").write_text("\n".join(md)+"\n")


def main(out):
    checked = json.loads((out / "source_audit.json").read_text())
    audit, req, rows = export(out)
    require(checked["config_id"] == audit["config_id"] and checked["source_verified"]
            and checked["token_ids_verified"], "source not verified")
    groups = {d: [r for r in rows if r["dataset"] == d] for d in DATASETS}
    stats = [s for d, group in groups.items() for s in summarize_dataset(d, group)]
    save(out / "metrics.json", stats)
    write_csv(out / "V6_JUDGE_METRICS.csv", stats)
    sample = blind(out, groups, req)
    cases = list(examples(groups, req))
    with (out / "examples.jsonl").open("w") as f, (out / "examples.md").open("w") as md:
        print("# V6 自动评分分歧样例\n", file=md)
        for r in cases:
            print(encode(r), file=f)
            print(f'## {NAMES[r["dataset"]]} · k={r["k"]} · {r["direction"]} · QID {r["qid"]} '
                  f'· order {r["order_id"]} · 出现 {r["frequency"]} 次\n', file=md)
            for field in ("Question", "Reference answer(s)", "Predicted answer"):
                print(f'**{field}**\n\n    {encode(r[field])}\n', file=md)
    hidden = {(r["dataset"], r["qid"]) for r in sample}
    excerpts = list(examples({d: [r for r in group if (d, r["qid"]) not in hidden]
                              for d, group in groups.items()}, req))
    summary = overview(groups, req)
    save(out / "overview.json", summary)
    render(out, audit, stats, sample, cases, excerpts, summary)
    print(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
