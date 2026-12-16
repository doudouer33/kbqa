# TokenES-R

TokenES-R：检索预算路由的稳健监督实验（v2）。在 `kbqa/` 仓库中独立开发轻量单步 RAG Pipeline，历史实验保留，不重构旧仓库。

## 研究目标

在固定 BM25 检索内容的前提下，离线利用段落顺序扰动估计各个检索预算的质量，构造稳健最小充分预算标签；部署时只依据问题文本预测 k，使用原始 BM25 顺序、一次检索与一次生成（k=0 不检索）。核心假设待验证。

- 预算：`0, 1, 2, 4, 8, 16, 32, 64`。
- 主 Reader：Qwen2.5-14B-Instruct，统一 Prompt `reader-en-v6`，温度 0，`max_tokens=256`；7B 作 G0 对照及 E4 泛化。
- 正式语料：FRAMES 原实验的 TFDS Wikipedia `20230601.en/1.0.0` 官方英文语料，五个数据集统一检索，约 100 词分段，Pyserini BM25。
- 数据集：NQ、TriviaQA、HotpotQA、MuSiQue、FRAMES。FRAMES 使用用户批准的 [项目内划分](frames_split_v1.json)，其余数据按正式方案隔离训练、试点和测试。
- 主评价：五个数据集统一基于标准答案计算 Acc、EM、F1。主结果用 Acc–实际输入 token 曲线，输出 token 和延迟另报。保留 FRAMES-dev 的 100 条人工评分校准与独立的 L3 问题改写。

## 导航

- 先读 [开发规则](AGENTS.md)、[实验计划](PLAN.md)、[当前交接](PROGRESS.md) 和 [正式方案](docs/protocol/TokenES-R_v2_正式实验方案.md)。
- [目录与迁移清单](docs/history/MIGRATION.md) · [历次运行记录](docs/history/PROGRESS.md)
- [开发与 CPU 验证](docs/runbooks/START.md) · [P2](docs/runbooks/P2_RUNBOOK.md) · [P3](docs/protocol/P3_PROTOCOL.md) · [FRAMES](docs/runbooks/FRAMES_RUNBOOK.md) · [G1](docs/runbooks/G1_RUNBOOK.md)
- [正式 Reader](docs/runbooks/FORMAL_READER_RUNBOOK.md) · [Judge 操作](docs/runbooks/JUDGE_RUNBOOK.md)
- [FRAMES 审计](results/frames/FRAMES_DEV_PIPELINE_AUDIT.md) · [旧语料](results/g1/G1_DIAGNOSTIC.md) · [正式语料](results/g1/G1_TFDS_DIAGNOSTIC.md)
- [Prompt 对照](results/prompt_comparison/PROMPT_COMPARISON.md) · [V6 原序](results/v6_original/V6_ORIGINAL_RESULTS.md) · [候选语义评分](results/judge/V6_JUDGE_RESULTS.md)
- [G2 双评分试点](results/g2/REPORT.md) · [CPU 复现](docs/runbooks/G2_RUNBOOK.md)
