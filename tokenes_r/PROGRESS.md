# PROGRESS.md — TokenES-R v2

最后更新：2026-12-07（同步 v2 正式实验方案与自动提交规则）

## 1. 当前状态

- 当前阶段：G0 / P0（待开始，只读摸底）
- 科学依据：TokenES-R_v2_正式实验方案.md，2026-12-05 版，2026-12-07 已同步工程与实验边界。
- 当前目标：验证固定 top-8 段落顺序变化对 Qwen2.5-14B/7B 在 HotpotQA 训练题上的正确性影响。
- 实验状态：尚无本轮 G0 结果；尚未实现或执行新流程；尚未确认正式运行环境。
- 已完成：核实五份文档已放入 `kbqa/tokenes_r/`，并同步 v2 的 E2 范围、单步 Pipeline 与结果复用规则、G0/G1 执行依赖及数据隔离。P0 的数据、检索、模型与推理环境摸底待执行。

| 项目 | 状态 |
| --- | --- |
| P0：环境及旧代码摸底 | NOT_STARTED |
| P1：G0 最小闭环实现 | NOT_STARTED |
| P2：Smoke test | NOT_STARTED |
| P3：G0 正式运行 | NOT_STARTED |
| G0 / G0′ / G1 | NOT_RUN |
| G2-A / G2-B / G2-C | NOT_RUN |
| 全量实验 | NOT_AUTHORIZED |

## 2. 已知仓库信息（只读远程根目录）

仓库：https://github.com/doudouer33/kbqa

2026-12-07 已确认远程默认分支根目录中存在以下候选资源。尚未阅读其实现、核实数据文件内部内容、确定当前 commit SHA，亦未检查服务器是否与远程同步。

| 候选资源 | 用途（待核实） |
| --- | --- |
| `raw_data/`、`processed_data/` | HotpotQA train、数据格式及答案 |
| `retriever_server/` | 旧检索服务与 BM25/索引接口 |
| `llm_server/` | 旧生成服务及模型调用 |
| `predict.py`、`evaluate.py`、`evaluate_final_acc.py` | 预测、评测和可能复用的归一化 |
| `analysis/`、`experiments/` | 历史实验及诊断材料 |
| `hotpot_500_500_rag_pipeline.md`、`hotpot_500_500_generated_files.md` | 历史数据和流程说明 |
| `requirements.txt`、`pyproject.toml`、`tests/` | 环境依赖与测试参考 |

根目录列表未显示 `tokenes_r/`、`AGENTS.md`、`PLAN.md`、`PROGRESS.md`；不代表其他分支、子目录或服务器 checkout 中一定不存在。

## 3. 当前执行配置与待核实项

| 字段 | 当前值 |
| --- | --- |
| Git branch / commit | `main`；文档提交前的 HEAD 为 `7ee5d45` |
| 服务器 checkout 路径 | `/media/hnu/hnu2021/dengxin/luoyichen/kbqa` |
| v2 原文在工作区的路径 | `tokenes_r/TokenES-R_v2_正式实验方案.md` |
| HotpotQA train 路径、版本、qid | 待检查 |
| 正式语料/索引 | v2 要求 Wikipedia 20231101.en + Pyserini；是否已建未知 |
| 旧 BM25 服务/索引及语料 | 待检查；尚未决定是否用于预试 |
| Reader | 14B-Instruct / 7B-Instruct（方案规定），checkpoint 路径未核实 |
| Python / vLLM / GPU 环境 | 待检查 |
| 正式采样与排列 seed | 尚未冻结；PLAN.md 建议 42 |
| Prompt / 输出上限 / 解析策略 | 待实现、验证、冻结 |
| G0 threshold | v2 初定 14B flip rate >= 10%；师兄确认情况未知 |
| 输出根目录 / 日志 / run_id | 待确定 |

## 4. 下一次 Agent 会话

1. 从 `kbqa/` 根目录启动 Codex，显式读取 `tokenes_r/` 下 AGENTS.md、PLAN.md、本文件、README.md 与 v2 原文。
2. 执行 PLAN.md 的 P0：检查仓库、数据、检索、生成和评测接口，以及服务器资源。不要先改旧代码或直接启动 GPU 全量任务。
3. 将实际路径、版本、可复用模块、语料身份、缺失项及下一条可执行命令填到本文件。
4. 如正式语料缺失，说明先用旧 BM25 做预试还是先建正式索引的代价，等用户明确批准。P0 完成后按用户授权进入 P1。

建议的起始只读命令（在实际仓库中执行，尚未运行）：

```bash
git status --short --branch
git rev-parse HEAD
git ls-files 'AGENTS.md' '*/AGENTS.md' '*/AGENTS.override.md'
ls -ld raw_data processed_data retriever_server llm_server analysis experiments tests
nvidia-smi
python --version
```

以上仅为摸底起点；数据路径、模型路径和完整运行命令不能在检查前编造。

## 5. 实验记录（当前无结果）

| Reader | 完整题数 | 有效观测数 | 原序 Acc | 扰动 Acc | 翻转题数 / 翻转率 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-14B-Instruct | — | — | — | — | — | NOT_RUN |
| Qwen2.5-7B-Instruct | — | — | — | — | — | NOT_RUN |

G0 结论：未执行，不可判定。历史 7B 实验的相邻 k 翻转数据仅为动机证据，不能当作本轮固定内容顺序扰动结果。

## 6. 会话日志（追加，保留历史）

### 2026-12-07 — 初始化

- 完成：三份 agent 开发文档初稿；只读确认远程根目录候选资源。
- 验证：仅远程文件/目录名称；无代码测试、无服务器命令执行、无模型生成。
- 决策（工程建议，待用户批准）：独立 `tokenes_r/` 目录；先 P0 再 G0 最小闭环；先小样本 smoke，再运行 200 题；如复用旧语料，单列 provisional 结果，正式语料需再核实。
- 阻塞/待核实：工作区路径、v2 原文位置、数据/索引/模型/GPU 可用性、最终 G0 配置。
- 下一步：执行 P0，记录实际可执行命令与 P1 方案。

### 2026-12-07 — 开发边界与 Baseline 范围确认

- 用户已确认：旧仓库内独立开发 `tokenes_r/`，新单步 Pipeline 独立实现，旧资源/成熟工具按需复用；Adaptive-RAG 从必跑 E2 降为可选端到端对照，相关工作保留，E1 不变。
- 文档修订：统一输入/检索/生成/路由/评测契约；从仓库根启动，所有新实现放在 tokenes_r/；不提前实现其他 Baseline 或多轮 RAG。
- 待同步：用户自行修改 v2 原文 E2 与工程段落；实际工作区是否放入五份文档仍待检查。没有修改远程仓库、服务器代码、环境或实验数据。
- 新增 P0 核实点：正式与旧语料身份、可复用评分工具及数据 ID/split；FRAMES-dev 来源与隔离在对应阶段核实。正式 G0 不得由旧语料 provisional 替代。
- 当前状态不变：P0 NOT_STARTED；下一步只读摸底，无新实验结果。

### 2026-12-07 — 核对文档与提交范围

- 在实际 checkout 核对五份文档。提交范围限于 `tokenes_r/`，旧实验改动留在工作区。
- `git status --short --branch`、`git remote -v` 和 `git -c core.quotePath=false status --short --untracked-files=all -- tokenes_r` 均成功。当前分支为 `main`，上游为 `origin/main`。
- v2 原文仍将 Adaptive-RAG 列为 E2 必跑对照。已批准的范围调整见 PLAN.md，原文待用户同步。
- 无代码测试、模型生成或 G0 结果。下一步按 PLAN.md 执行 P0，可从 `git ls-files 'AGENTS.md' '*/AGENTS.md' '*/AGENTS.override.md'` 开始。

### 2026-12-07 — 同步 v2 正式实验方案

- Adaptive-RAG 调整为可选端到端系统级对照。E2 的七项必需基线共用单步 RAG 框架，检索后特征的额外信息和开销单列。
- 明确 `tokenes_r/` 独立实现、单次 BM25 检索与 top-64 缓存、统一记录接口及同生成条件下的复用规则。旧环境下的 G0 预试标记 `provisional`，G1 确定正式语料后复核 G0，再做 Go/No-Go 决策。
- 补充 G1 可用数据范围及 FRAMES 划分核实、冻结和五折隔离要求，保留 E4 整体留出。P0 未启动，未开发代码或运行实验。
- 用户授权后续每次完成代码改动后自动提交并推送。提交范围、验证和推送规则见 AGENTS.md 第 6 节。
- 下一步仍按 PLAN.md 的 P0 执行，待后续任务启动时核实正式索引和可复用资源。FRAMES-dev/test 的实际来源与样本划分待对应阶段核实。

### 后续会话记录模板

- 日期 / 阶段 / commit：
- 完成事项 / 修改文件：
- 实际命令与退出状态：
- 测试及关键输出：
- 运行配置 / run_id / 产物路径：
- 结果与分母 / gate 状态：
- 阻塞与风险 / 用户批准的协议变更：
- 下一步与可直接执行的命令：

每次会话应同步更新顶部状态、真实配置及实验记录。只把已执行且核实的工作标记为完成。
