# PROGRESS.md — TokenES-R v2

最后更新：2026-12-07（完成 G0 / P0 资源盘点）

## 1. 当前状态

- 当前阶段：G0 / P0 已完成，等待授权进入 P1。
- 科学依据：TokenES-R_v2_正式实验方案.md，2026-12-05 版，2026-12-07 已同步工程与实验边界。
- 当前目标：验证固定 top-8 段落顺序变化对 Qwen2.5-14B/7B 在 HotpotQA 训练题上的正确性影响。
- 实验状态：G0 未运行，gate 不可判定。7B 在 A800 上的服务已通过端口转发验证；14B 本地权重齐全，A800 尚未部署；正式 Pyserini 索引未找到。
- 已完成：读完本目录五份文档，核对训练集全量记录、旧索引、Reader 权重、本机与 A800 的推理环境、共享服务和旧评测工具。只读取训练题和旧实验配置、日志及历史训练检索记录，未发出生成请求。

| 项目 | 状态 |
| --- | --- |
| P0：环境及旧代码摸底 | DONE |
| P1：G0 最小闭环实现 | NOT_STARTED |
| P2：Smoke test | NOT_STARTED |
| P3：G0 正式运行 | NOT_STARTED |
| G0 / G0′ / G1 | NOT_RUN |
| G2-A / G2-B / G2-C | NOT_RUN |
| 全量实验 | NOT_AUTHORIZED |

## 2. P0 核实结果

### 仓库与训练数据

- 工作区位于 `PowerEdge-R740-70:/media/hnu/hnu2021/dengxin/luoyichen/kbqa`，远端为 <https://github.com/doudouer33/kbqa>。开始时 `main` 与 `origin/main` 均指向 `548b39c089136db49f17a393c4e7e21ce9f46918`，另用 `git ls-remote` 核对一致。未见根级 AGENTS.md，追踪的适用规则为 `tokenes_r/AGENTS.md`。旧实验有既存工作区改动，初始暂存区为空。v2 原文可读，E2 的 Adaptive-RAG 已同步为可选。
- P1 建议使用 `raw_data/hotpotqa/hotpot_train_v1.1.json`（541 MiB，SHA-256 `26650cf50234ef5fb2e664ed70bbecdfd87815e6bffc257e068efea5cf7cd316`）。用 `ijson` 全量流式核对 90,447 条记录和 90,447 个唯一 `_id`，问题及原始答案均非空；每题有两个不同的金标准标题，均见于该题源 `context`。映射 `_id → qid`、`question → question`、`answer → [answer]`、`supporting_facts[][0] → gold_titles`，保留 `dataset=hotpotqa, split=train`。`context` 仅用于检查证据，Reader 输入来自 BM25。
- `processed_data/hotpotqa/train.jsonl`（583 MiB，SHA-256 `467e0b75bcf6e913d699d66bfdd90305e16bf2994bc09e1fd9e5b43f32dfce26`）的 `question_id`、`question_text`、`answers_objects[].spans` 全量与原始文件一致；从 `contexts[].is_supporting` 标记得到的标题集合有 13 题与原始不同（比较时已去除标题两端空白）。`processing_scripts/process_hotpotqa.py` 按段落文本去重并据文本回查标题。29 条的 `annotated_only_train.jsonl` 有 4 条问题和 3 条答案与原始不同；旧 `experiments/hotpotqa_train_5000/data/train_5000.jsonl` 是曾排除 15 条旧 few-shot 样本后抽取的子集。G0 建议以原始 train 为采样源。
- 原始 train 有 7 条答案在旧归一化后为空。复核了按 qid 排序后 seed 42 抽 200 题的可行性，样例抽样中零条受此影响；未冻结 qid 清单。应在冻结前校验并报告空归一化 gold；如果遇到它，先确认评分或纳入规则。

### 检索语料与索引

| 资源 | 实测与复用决策 |
| --- | --- |
| 正式 `wikimedia/wikipedia` `20231101.en` + Pyserini BM25 | 在本机项目、用户可见的候选数据/缓存目录和 A800 用户 NAS/缓存目录中未找到可核实的 dump、分段语料或正式索引。已检查的本机 Python 环境及 A800 `vllm061` 均无 Pyserini/Pyjnius。本机 PATH 无 Java，旧 Elasticsearch 自带 OpenJDK 15.0.1，另需核对正式锁定版本的 Java/Python 依赖。正式 G0 检索尚不可用。 |
| 旧 HotpotQA BM25 | 本机 `raw_data/hotpotqa/wikpedia-paragraphs/`（约 1.5 GiB）。`download/raw_data.sh` 指向 Stanford 的 `enwiki-20171001-pages-meta-current-withlinks-abstracts`；`retriever_server/build_index.py` 将一篇摘要的句子拼为一条文档，title/正文用 English analyzer。ES 7.10.2 本地 `elasticsearch-7.10.2/data/nodes/0/indices/-haaVa3LTPuOLKELkUdPgQ/0/index`，索引名 `hotpotqa` 由元数据及历史日志确认。用自带 Lucene 8.7.0 `DirectoryReader` 只读打开 `segments_9`，实测 5,233,329 条有效文档。 |
| 旧 DPR Wiki | `raw_data/wiki/psgs_w100.tsv`（约 13 GiB），本机 Elasticsearch 的 `wiki` 索引 UUID `kBomwArwSMSYwDt7MwYXkA`，同法读取 `segments_14` 得到 21,015,324 条。该语料是旧 DPR 分段语料。 |
| 旧服务和缓存 | 本机 `127.0.0.1:8000`（Retriever）和 `:9200`（ES）均拒绝连接，旧共享服务没有启动或改动。`retriever_server/serve.py` 提供 `POST /retrieve/`；旧 HotpotQA 正式配置使用 `corpus_name=hotpotqa`、`document_type=title_paragraph_text`。包装层按文本去重并按分数排序后截断，返回 source ID、标题、正文和 `score`，未显式保留 Elasticsearch 命中原始 rank。旧 train-5000 k=8 的 `contexts.jsonl` 有 5,000 个 qid，其中 4,768 个有 8 段，覆盖拟议的 200 题中的 13 题。其 `raw_contexts` 只含旧过滤后的有序标题和正文，可用作历史格式参考，缺少完整且有分数、原始排名和 ID 的检索缓存。 |

建议在用户同意后优先用已确认的 2017 HotpotQA Elasticsearch 分片做 `provisional` 预试，恢复经授权的只读接口或用独立实例读取副本。薄适配器优先读取单次 ES `_search` 的有序 hits，保留 `_score`、ID 和返回 rank；如果走旧 Retriever，需单列其去重、排序与返回顺序。用训练题验收文档数、字段、8 段唯一性和接口顺序后再生成。复用旧索引省去下载和建索引，正式 G0 仍需按 v2 在 G1 确认的统一语料上复核。本机 `/media/hnu` 实测余约 102 GiB，正式语料、分段文件及索引需要另行确认存储位置和容量。

### Reader、推理环境与真实访问路径

| 资源 | 已核实 |
| --- | --- |
| 主机与转发 | 用户确认 Reader 在另外的 A800 机器部署。本机 SSH 配置别名 `a800`，运行中的 SSH 转发为本机 `127.0.0.1:18000` → `a800:8002`。本机历史 `:8002` 和 `:8010` 拒绝连接。对当前转发做 `GET /health`、`GET /version` 和 `GET /v1/models` 都得到 HTTP 200。 |
| 现有 7B | `http://127.0.0.1:18000/v1` 只公布 `Qwen2.5-7B-Instruct`，服务的 `max_model_len=32768`。A800 上实际进程从 `/nas/luoyichen/llm_model/Qwen2.5-7B-Instruct` 启动，4/4 分片，权重 15,231,233,024 字节。和本机 `/media/hnu/LLM/qwen2.5-7B-Instruct` 的模型配置、分片索引及两个 tokenizer 文件 SHA-256 一致。服务为 vLLM 0.6.1.post1；OpenAPI 确认有 chat completions、支持 token ID 输入的 completions 和 `/tokenize`。合成消息只分词，远端返回 20 个 token，与本机 chat template 的完整 token ID 序列一致。 |
| 14B | 用户确认 A800 尚未部署。已核查的 A800 用户模型目录和缓存中未找到 14B；本机有 `/media/hnu/LLM/Qwen2.5-14B-Instruct`，8/8 分片，29,540,067,328 字节 BF16（约 27.5 GiB）。两套本机权重均按分片索引逐一查验 safetensors header、张量映射和偏移；未加载权重，也未全量校验分片哈希。两套 checkpoint 的 `max_position_embeddings=32768`、无 RoPE scaling；tokenizer 自报 131072，实际限长按模型/引擎配置并留出输出预算。 |
| A800 运行环境 | 通过 SSH 只读核实 4 张 A800-SXM4-80GB，驱动 470.161.03，快照各卡剩余 35,062 / 56,042 / 63,595 / 1,936 MiB，均已有进程占用；部署前需确认分配。现有 7B 环境为 `/nas/luoyichen/miniconda3/envs/vllm061/bin/python`，Python 3.10.20、vLLM 0.6.1.post1+cu118、Torch 2.4.0+cu118、Transformers 4.45.1、tokenizers 0.20.3。容器根盘仅余约 2.7 GiB，权重与服务产物应放在已挂载的 `/nas`，另行确认写入位置和配额。 |
| 本机运行环境 | `/media/data/conda/dengxin/vllm/bin/python` 为 Python 3.12.13、vLLM 0.23.0、Torch 2.11.0（CUDA 13.0）、Transformers 5.12.0、tokenizers 0.22.2、ijson 3.5.0。屏蔽 GPU 后实测可导入 `LLM` / `SamplingParams`，离线加载两个本地 tokenizer 并渲染 chat template。本机 `/usr/bin/python3` 为 3.12.3；旧 `/home/dengxin/miniconda3/envs/adaptiverag/bin/python` 为 Python 3.8.20（ES client 7.9.1、ujson 5.10.0、Transformers 4.26.0.dev0，无 vLLM）。本机单张 24 GiB RTX 4090，14B BF16 权重超过单卡显存，本机主要承担数据、检索、评测和预分词。 |

- A800 上的启动参考是 `/nas/luoyichen/vllm-deploy/start-qwen25-7b.sh`，调用 `vllm.entrypoints.openai.api_server`，脚本给出 BF16、单卡张量并行和 32768 上下文选项。历史 `qwen25-8002.log` 的一次初始化记录显示前缀缓存关闭，不能据此冻结现有服务配置。14B 可参考同一入口，经确认后以独立日志、loopback 监听和独立端口启动。候选远端 `:8003` 在 P0 快照中无监听，候选本机转发端口为 `:18001`，部署时重新检查。

### 旧评测和编排

- `official_evaluation/hotpotqa/hotpot_evaluate_v1.py` 的 `normalize_answer`、EM 和带 yes/no/noanswer 特判的 token F1 可作为复用候选。现有模块顶层依赖 `ujson`，在旧环境直接运行了 7 项断言。主 Acc 延用 `evaluate_final_acc.py` 的逐标准答案、归一化后子串匹配语义，仅接收提取后的最终答案。用测试显式固定字面子串的边例，例如 `no` 匹配 `not sure`；空归一化 gold 必须先验证，避免空串无条件命中。
- `evaluate.py` 和 `evaluate_final_acc.py` 中旧 `answer_extractor` 找不到匹配时会返回整段；旧评测还绑定 Jsonnet、旧预测目录或 DROP/SQuAD 指标。G0 独立实现固定末行提取与观测汇总。`analysis/hotpot_formal_1000_20261014/` 的历史逐 k F1 曲线用于背景；`analysis/hotpot_formal_runner/` 的配置指纹、原始响应先落盘和恢复核对适合参考。`predict.py` 会调旧 Jsonnet 可配置推理，`llm_server/serve.py` 在启动时加载 Transformers 模型，旧 HotpotQA 正式配置使用 15-shot、原答案提取和上下文过滤。G0 使用独立编排、零样本 prompt 和 v2 Acc。

## 3. P1 实施建议（等待授权）

1. **独立入口和训练清单。** 在 `tokenes_r/` 先完成 CPU 可测的运行骨架。建议按 qid 排序，用固定 seed 42 无放回采样，保存源 SHA-256、采样规则、Python 版本和有序 qid 清单。输出建议用已验证被根 `.gitignore` 忽略的 `tokenes_r/cache/g0/<run_id>/`，manifest 标明 `official` 或 `provisional`。新 run 独立路径，恢复时核对数据、索引、排列、Reader、prompt 与解码配置的身份。
2. **一次检索和共享排列。** 定义检索缓存契约并用 fixture 验收，预算固定 k=8。正式后端加载明确的本地 Pyserini 索引路径，每题缓存 top-64 再取前缀；获批的旧 ES 预试可仅缓存 top-8。保存原始 BM25 来源、分数、排名、ID 和正文，短列表或重复 ID 单列失败。用稳定的逐题 seed 保存原序和三种互异排列，两 Reader 共享；prompt 使用逐段固定格式，原始 rank/分数仅入日志。
3. **Reader 和 token。** 按配置注入模型路径或 base URL 和实际 model ID。A800 上优先复用已有 CUDA 11.8 环境，给 14B 单独选有余量且获分配的卡，在获授权后核实/同步 checkpoint 至 NAS，以独立端口部署并通过 SSH 转发接入，保留 7B 服务。v2 的正式批量方式可在 A800 运行离线 `LLM.generate`。如果拟用现成 HTTP 服务做预试，优先传入本机官方 chat template 预分词后的 token IDs，并核对服务 `usage`；正式如果沿用 HTTP，先确认运行方式及一致的推理配置。冻结零样本 prompt、temperature=0、输出上限、前缀缓存和实际输入上限。逐输入检查 `prompt_tokens + max_tokens`，超限单列，四种排列均使用完整同一批段落。记录生成耗时、批量吞吐、请求级延迟和可取得的 token/缓存字段，缺失值显式记空。
4. **评测和恢复。** 候选格式为唯一的非空 `Final answer: ...` 末行。只对该行计算 Acc、EM、F1。持久化 `(dataset, split, qid, k, order_id, reader, run/config)` 及原始输出、实际排列、token、状态；按键验证、恢复和去重。基础设施失败、输出截断、格式错误分别记录，格式错误是否按 Acc=0 计入是开跑前待确认项。报告预期分母和完整题数，按每题四次 Acc 含 0 与 1 计算 flip。CPU 测试覆盖抽样、前缀与段落集合、种子、答案边例、token、失败和恢复；P2 获批后再用 3–5 题（含重复输入诊断）验证实际上下文、引擎 token、格式及延迟。

## 4. 阻塞与交接

- **P1 可先推进 CPU 部分。** 真实的 14B 运行需确认远端权重来源、NAS 目标路径、卡与独立端口。7B 当前端点已核实，正式运行前还需冻结两 Reader 的配置和输入上限。若旧 BM25 预试获批，先确认服务所有者、隔离方案及 live 查询；正式 G0 另需准备 `20231101.en` 与 Pyserini BM25。FRAMES 来源隔离留待对应阶段。
- **需要确认的实验设置。** 是否先走旧 HotpotQA BM25 预试；14B 的 A800 部署和资源分配；正式生成方式、格式失败口径和师兄对初定 10% 门槛的确认。P0 没有改变科学配置。
- **可直接复查的命令。** 以下从本机仓库根执行，检查当前端点和算力。P1 入口及生成命令随实现交付。

```sh
cd /media/hnu/hnu2021/dengxin/luoyichen/kbqa
git status --short --branch
curl --noproxy '*' --fail --silent --show-error --max-time 5 http://127.0.0.1:18000/v1/models
ssh -S none -o BatchMode=yes -o ClearAllForwardings=yes -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -o ConnectTimeout=8 a800 nvidia-smi
```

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

### 2026-12-07 — 完成 P0 只读盘点

- Git 检查：`git status --short --branch`、`git ls-files 'AGENTS.md' '*/AGENTS.md' '*/AGENTS.override.md'`、`git rev-parse HEAD`、`git ls-remote --exit-code origin refs/heads/main` 和 `git check-ignore -v tokenes_r/cache/g0/provisional/manifest.json` 均退出 0。
- CPU 检查：`sha256sum raw_data/hotpotqa/hotpot_train_v1.1.json processed_data/hotpotqa/train.jsonl`、Python 流式对齐 90,447 条 raw/processed 训练记录、本机两个 tokenizer 的加载和分片 header 核验，以及旧 HotpotQA 评分的 7 项断言均退出 0。使用 Elasticsearch 自带 Java 与 Lucene `DirectoryReader` 打开四个现有索引的脚本退出 0。诊断脚本临时放在 `/tmp`，资源路径和观测值已记录在第 2 节。
- 服务检查：本机历史端口的 `curl` 检查返回连接错误（退出 7）。`ssh -o BatchMode=yes` 访问 `a800` 只读获取 GPU、进程、环境与模型资料，退出 0。当前 `:18000` 的健康、版本、模型列表、OpenAPI 查询和合成消息的 `POST /tokenize` 均成功。没有启动服务、占用 GPU 或运行 G0 生成。
- 交付仅含本文档。P1、P2、P3 尚未开始，测试题未用于实验。进入下一阶段先复查第 4 节的真实端点，再按获批范围实施。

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
