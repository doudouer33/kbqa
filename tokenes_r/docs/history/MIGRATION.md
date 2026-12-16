# 目录与迁移清单（2026-12-16）

路径以 tokenes_r 为起点。历史基线为 d8d3bbd。旧版 PROGRESS 全文归档，根目录另写交接。README 的开发与启动章节移至 START。历史命令均从 kbqa 执行，归档中的运行目录仍指当时的现场。

| 原文件 | 现位置 |
| --- | --- |
| FORMAL_READER_RUNBOOK.md | [docs/runbooks/FORMAL_READER_RUNBOOK.md](../../docs/runbooks/FORMAL_READER_RUNBOOK.md) |
| FRAMES_DEV_PIPELINE_AUDIT.md | [results/frames/FRAMES_DEV_PIPELINE_AUDIT.md](../../results/frames/FRAMES_DEV_PIPELINE_AUDIT.md) |
| FRAMES_RUNBOOK.md | [docs/runbooks/FRAMES_RUNBOOK.md](../../docs/runbooks/FRAMES_RUNBOOK.md) |
| G1_DIAGNOSTIC.md | [results/g1/G1_DIAGNOSTIC.md](../../results/g1/G1_DIAGNOSTIC.md) |
| G1_RUNBOOK.md | [docs/runbooks/G1_RUNBOOK.md](../../docs/runbooks/G1_RUNBOOK.md) |
| G1_TFDS_DIAGNOSTIC.md | [results/g1/G1_TFDS_DIAGNOSTIC.md](../../results/g1/G1_TFDS_DIAGNOSTIC.md) |
| JUDGE_RUNBOOK.md | [docs/runbooks/JUDGE_RUNBOOK.md](../../docs/runbooks/JUDGE_RUNBOOK.md) |
| P2_RUNBOOK.md | [docs/runbooks/P2_RUNBOOK.md](../../docs/runbooks/P2_RUNBOOK.md) |
| P3_PROTOCOL.md | [docs/protocol/P3_PROTOCOL.md](../../docs/protocol/P3_PROTOCOL.md) |
| PROGRESS.md | [docs/history/PROGRESS.md](../../docs/history/PROGRESS.md) |
| PROMPT_COMPARISON.md | [results/prompt_comparison/PROMPT_COMPARISON.md](../../results/prompt_comparison/PROMPT_COMPARISON.md) |
| README.md 开发与启动 | [docs/runbooks/START.md](../../docs/runbooks/START.md) |
| TokenES-R_v2_正式实验方案.md | [docs/protocol/TokenES-R_v2_正式实验方案.md](../../docs/protocol/TokenES-R_v2_正式实验方案.md) |
| V6_JUDGE_COST.png | [results/judge/V6_JUDGE_COST.png](../../results/judge/V6_JUDGE_COST.png) |
| V6_JUDGE_DELTA.png | [results/judge/V6_JUDGE_DELTA.png](../../results/judge/V6_JUDGE_DELTA.png) |
| V6_JUDGE_METRICS.csv | [results/judge/V6_JUDGE_METRICS.csv](../../results/judge/V6_JUDGE_METRICS.csv) |
| V6_JUDGE_RESULTS.md | [results/judge/V6_JUDGE_RESULTS.md](../../results/judge/V6_JUDGE_RESULTS.md) |
| V6_ORIGINAL_QUALITY_COST.csv | [results/v6_original/V6_ORIGINAL_QUALITY_COST.csv](../../results/v6_original/V6_ORIGINAL_QUALITY_COST.csv) |
| V6_ORIGINAL_QUALITY_COST.png | [results/v6_original/V6_ORIGINAL_QUALITY_COST.png](../../results/v6_original/V6_ORIGINAL_QUALITY_COST.png) |
| V6_ORIGINAL_RESULTS.md | [results/v6_original/V6_ORIGINAL_RESULTS.md](../../results/v6_original/V6_ORIGINAL_RESULTS.md) |

根目录四份文档负责导航、规则、计划和当前状态。既有 Python、ops、tests、冻结 JSON 清单原位保留。docs/protocol 保存协议，docs/runbooks 保存命令，docs/history 保存历史。results 按阶段保存可提交汇总。

G2 的 labels 负责标签和重采样，routing 负责冻结向量、有序回归与分折，baselines 负责对照，experiments/g2 负责运行，results/g2 保存报告与汇总。cache 中的数据库、预测、向量及逐题输出不入库。语料、索引和模型路径不变。
