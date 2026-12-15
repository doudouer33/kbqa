# TokenES-R

TokenES-R：检索预算路由的稳健监督实验（v2）。在 `kbqa/` 仓库中独立开发轻量单步 RAG Pipeline，历史实验保留，不重构旧仓库。

## 研究目标

在固定 BM25 检索内容的前提下，离线利用段落顺序扰动估计各个检索预算的质量，构造稳健最小充分预算标签；部署时只依据问题文本预测 k，使用原始 BM25 顺序、一次检索与一次生成（k=0 不检索）。核心假设待验证。

- 预算：`0, 1, 2, 4, 8, 16, 32, 64`。
- 主 Reader：Qwen2.5-14B-Instruct，统一 Prompt `reader-en-v6`，温度 0，`max_tokens=256`；7B 作 G0 对照及 E4 泛化。
- 正式语料：FRAMES 原实验的 TFDS Wikipedia `20230601.en/1.0.0` 官方英文语料，五个数据集统一检索，约 100 词分段，Pyserini BM25。
- 数据集：NQ、TriviaQA、HotpotQA、MuSiQue、FRAMES。FRAMES 使用用户批准的 [项目内划分](frames_split_v1.json)，其余数据按正式方案隔离训练、试点和测试。
- 主评价：五个数据集统一基于标准答案计算 Acc、EM、F1。主结果用 Acc–实际输入 token 曲线，输出 token 和延迟另报。保留 FRAMES-dev 的 100 条人工评分校准与独立的 L3 问题改写。

## 文档入口

| 文件 | 用途 |
| --- | --- |
| `AGENTS.md` | Agent 长期开发规则与科研不变量 |
| `PLAN.md` | 前置检查的实施步骤、验收和后续 gate |
| `P2_RUNBOOK.md` | P2 预试环境和双 Reader 操作命令 |
| `P3_PROTOCOL.md` | 200 题 provisional 预试冻结设置和评分 |
| [FORMAL_READER_RUNBOOK.md](FORMAL_READER_RUNBOOK.md) | V6 五数据集原序基线、历史 G0/G1、共享服务恢复与审计 |
| [V6_JUDGE_RESULTS.md](V6_JUDGE_RESULTS.md) · [操作说明](JUDGE_RUNBOOK.md) | 44,000 条预测的候选语义评分、配对区间、原序曲线与盲评抽样 |
| [V6_ORIGINAL_RESULTS.md](V6_ORIGINAL_RESULTS.md) | V6 八档指标、并发诊断和质量–成本曲线 |
| [PROMPT_COMPARISON.md](PROMPT_COMPARISON.md) | 五个数据集的 V4/V5/V6 小样本配对对照、运行和审计 |
| [FRAMES_RUNBOOK.md](FRAMES_RUNBOOK.md) | FRAMES 样本划分、标注解析和 G0′ 复核命令 |
| [G1_RUNBOOK.md](G1_RUNBOOK.md) | 正式语料资源、分段与可恢复的 Lucene 索引构建 |
| [G1_TFDS_DIAGNOSTIC.md](G1_TFDS_DIAGNOSTIC.md) | 正式 TFDS 语料的固定前缀召回、新旧对照与时效性诊断 |
| [G1_DIAGNOSTIC.md](G1_DIAGNOSTIC.md) | 旧 `20231101.en` 索引的历史固定样本诊断 |
| `PROGRESS.md` | 实际环境、运行状态、结果及跨会话交接 |
| `TokenES-R_v2_正式实验方案.md` | 用户提供的科学协议原文；按批准的调整同步 |
| `README.md` | 项目概览与启动入口 |

## 开发与启动

从实际 `kbqa/` 根目录启动 Codex（根目录路径因服务器而异）：

```bash
cd /path/to/kbqa
codex
```

会话开始时阅读 `tokenes_r/` 的项目文档与正式方案，从 PROGRESS.md 的实际断点接续。

### P1 CPU 验证

以下从 `kbqa/` 根目录运行。本机已有 Python 3.12、`ijson` 和 `transformers`。旧 HotpotQA 评分模块需要 `ujson`，可安装到项目忽略目录。

```sh
tokenes_python=/media/data/conda/dengxin/vllm/bin/python
tokenes_deps="$PWD/tokenes_r/cache/p1-deps"
"$tokenes_python" -m pip install --target "$tokenes_deps" ujson==5.10.0
export PYTHONPATH="$tokenes_deps${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1

"$tokenes_python" -m unittest discover -s tokenes_r/tests -v
"$tokenes_python" -m tokenes_r.g0 sample \
  --train-file raw_data/hotpotqa/hotpot_train_v1.1.json --sample-size 200
```

`sample` 仅输出训练样本清单、来源哈希和采样设置。qid 排序后以 seed 42 无放回抽样。运行参数见 `python -m tokenes_r.g0 run --help`。

### P2 provisional Smoke Test 入口

在本机 CPU 环境执行。隔离 ES 使用 `http://127.0.0.1:19220`，transport 为 loopback `19320`。NAS 的默认预检要求为模型目录及适用上级路径至少 35 GiB 可用。本轮采用用户批准的限速迁移与逐文件 SHA-256 实测。ES、NAS 和 A800 GPU 3 的 Reader 切换步骤见 [P2 操作清单](P2_RUNBOOK.md)。

第一阶段前填写 `G0_ES_URL`、`G0_ES_INDEX_UUID`、`G0_14B_URL` 和两端的 release。7B release 基于实测部署，14B release 根据本机权重校验清单和启动配置预先固定。两阶段沿用 `tokenes_r/cache/p2-smoke-001-preflight/reader-releases.env` 中的值。切换需等 7B 主观测、诊断和恢复去重核对完成，并确认 7B 停机窗口。第二阶段前核实 14B 的权重清单、引擎配置和 tokenizer token IDs。7B 默认使用已有本机转发。若服务公布的模型 ID 不同，传对应的 `--model-7b` 或 `--model-14b`。

```sh
g0_smoke() {
  "$tokenes_python" -m tokenes_r.g0 run \
    --train-file raw_data/hotpotqa/hotpot_train_v1.1.json --sample-size 5 \
    --output tokenes_r/cache/g0/p2-smoke-001 \
    --es-url "${G0_ES_URL:?}" --index hotpotqa --index-uuid="${G0_ES_INDEX_UUID:?}" \
    --url-7b "${G0_7B_URL:-http://127.0.0.1:18000/v1}" --release-7b "${G0_7B_RELEASE:?}" \
    --tokenizer-7b /media/hnu/LLM/qwen2.5-7B-Instruct \
    --url-14b "${G0_14B_URL:?}" --release-14b "${G0_14B_RELEASE:?}" \
    --tokenizer-14b /media/hnu/LLM/Qwen2.5-14B-Instruct \
    --order-seed 42 --max-tokens 256 --timeout 90 --workers 1 "$@"
}
g0_smoke --only-reader 7b
# 完成 7B 验收并在获准窗口切换到 14B 后运行
g0_smoke --resume --only-reader 14b
```

如需认证，传 `--api-key-env-7b` 或 `--api-key-env-14b` 并指定保存密钥的环境变量名。密钥值不落盘。该入口需要服务支持整数 token ID 形式的 `/v1/completions`。

同一配置加 `--resume` 恢复，两个 Reader 的配置和输出目录在两个阶段保持一致。`--only-reader` 只决定本阶段发给哪个 Reader 请求，整份汇总仍包含两者的分母。已提交的成功检索和终态生成会复用，未写入的观测与 API 失败可补跑。短列表、重复段落或检索错误会保留尝试记录，恢复时重新检索相应题目。改动实验配置后使用新目录。客户端中断于服务返回与本地提交之间时，恢复可能重发该请求。

NAS 隔离重试使用 `python -m tokenes_r.ops.seed_p2_retry <原运行目录> <新运行目录> --release-14b <新 release>`，继承五题检索和二十条已验证 7B 观测，并保留来源及单独诊断。A800 使用 `ops/p2_nas_reader.py` 将该 14B 进程的临时目录、缓存和异常转储定向到私有 NAS 运行目录。该启动器关闭独立前端进程和前缀缓存，使用 `--check` 可在 GPU 屏蔽环境验证 NAS 路径。实际命令和 release 见 PROGRESS.md。

### P1 运行产物与评分候选

- `manifest.json` 和 `questions.jsonl` 保存配置、版本、源码指纹和完整问题清单。检索成功后，两个 Reader 共用 `retrieval.jsonl` 的 top-8 和 `contexts.jsonl` 的四种排列。
- `run.sqlite3` 按键逐次提交尝试记录。运行结束时导出 `predictions.jsonl` 的每键最新观测、`per_question.jsonl` 的逐题翻转和 `summary.json` 的分母、状态、质量和成本。退出码 0 表示本次所选 Reader 的观测、输入计数核对和输出 token 均齐全，2 表示缺失或异常，1 表示运行错误。整轮 P2 需在汇总中核对两个 Reader 各 20 条。输出目录在 Git 忽略范围内。
- 两个 Reader 使用相同的零样本提示和 `temperature=0`。仅对唯一的非空 `Final answer:` 末行评分，Acc 为归一化标准答案的子串匹配。格式失败、截断、超长和输入 token 计数不符均单列，候选规则下无 Acc。翻转率以具有四次有效 Acc 的题为分母。
- 延迟为客户端逐请求往返时间。请求吞吐量按历次请求活跃时段的并集计算。缓存 token 和引擎 usage 缺失时保留空值。P2 核实后再冻结候选配置。

## Pipeline 与复用边界

```text
统一问题记录 → BM25 检索并缓存 top-64 → k 前缀 / 顺序扰动
             → Reader 批量生成 → 统一评测与逐观测记录
             → 离线标签构造 → 预算路由 → 原序结果查表评估
```

G0 仅需固定 top-8。旧数据、模型、推理环境、检索服务及经验证的工具函数可以复用；新编排不依赖旧 `predict.py`、`runner.py` 或 Jsonnet。旧语料预试必须标记 provisional，正式结论使用最终统一语料。新代码、配置、测试与实验文档在本目录内，数据/索引/权重和大型输出不入 Git。

统一问题键、检索段落身份/分数、生成配置与路由输出。能共享原序答案的预算 Baseline 直接复用同输入同配置观测；不同输入或检索策略另跑，不混用结果。字段和评测规则见 AGENTS.md、PLAN.md。

## 实验路线

1. G0：HotpotQA train 200 题、k=8、每题四种顺序、14B 与 7B；14B 初定翻转率门槛 10%。
2. G0′ / G1：FRAMES 需求诊断、正式语料与召回/质量曲线。
3. G2-A/B/C：标签可靠性、可学习性、原序部署质量–成本收益。
4. Go/No-Go 通过且获授权后启动全量 E1/E2；再按正式方案安排 E3–E7。

E1 保留八类标签策略，包括同观测 DARS 式。E2 比较固定 k/上凸包、按数据集分配 k、token 匹配随机、Adaptive-k、SAGE 式、Query Clustering、跳数分类器。Adaptive-RAG 仅作相关工作或可选系统级对照，不要求实现三策略分类或多步 RAG。检索后路由的额外信息与成本须单列；具体方法适配在后续阶段核实。

## 当前状态

用户已冻结 V6。五数据集八档 BM25 原序基线使用此前冻结的 1,000 题与同一 Top-64，8,000 条观测已验收，其中复用 300 条 V6，新增 7,700 条。FRAMES-dev 保存完整预测，当前继续使用字符串评分。V6 G0 四序翻转 21/200，G2 试点扰动已完成。五组 44,000 个键已完成 14B [候选语义评分](V6_JUDGE_RESULTS.md)，500 条独立盲评样本待真人验证，尚未构造 G2 标签或训练路由器。见 [正式结果](V6_ORIGINAL_RESULTS.md) 与 [V6 原序操作清单](FORMAL_READER_RUNBOOK.md#v6-正式原序基线)。下方 G0 与 FRAMES-dev 曲线是 V4 的历史结果。

P3 的 200 题旧索引预试由用户确认通过数值条件，14B 翻转率为 16.5%。正式 G0 已在 TFDS 上复核通过，14B 翻转 27/200（13.5%）。G0′ 在冻结的 200 题 FRAMES-dev 上得到 Spearman 0.2132，未达初定门槛。G1 完成 TFDS `20230601.en/1.0.0` 的语料及索引验收和冻结 1,000 题召回复跑。FRAMES-dev 直接标题覆盖 610/621（98.23%），超过 90% 门槛。用户已冻结该语料与 BM25 设置。G1 已完成八档各 200 条原序主观测，质量曲线满足前置检查的非平坦条件。闭卷正确率为 14.0%，是本轮点估计最高的一档。100 条人工盲评样本及空白评分表已冻结，真人评分待完成。详见 [G1_TFDS_DIAGNOSTIC.md](G1_TFDS_DIAGNOSTIC.md) 和 [PROGRESS.md](PROGRESS.md)。
