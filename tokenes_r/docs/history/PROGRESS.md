# PROGRESS.md — TokenES-R v2

最后更新：2026-12-15（V6 候选语义评分与审计完成，盲评待执行）

## 1. 当前状态

- 当前阶段：TFDS Wikipedia `20230601.en/1.0.0` 全量下载已校验。按同一标题规则复算，冻结 FRAMES-dev 的覆盖从旧语料 492/621（79.23%）增至 610/621（98.23%），已通过 90% 门槛。完整 BM25 索引和冻结 G1 的 1,000 题 Top-64 与八档召回均已完成。五个数据集统一使用标准答案 Acc、EM、F1，FRAMES-dev 后续保留 100 条人工评分校准。L3 的 72B 问题改写单独安排。
- 科学依据：docs/protocol/TokenES-R_v2_正式实验方案.md，2026-12-05 版，2026-12-09 已同步用户批准的统一语料与评价协议。
- 实验状态：G0′ 在冻结的 200 道 FRAMES-dev 得到 Spearman 0.2132（95% CI 0.0786–0.3454），未达初定门槛。用户接受 G0′ 结果，按方案将复杂层按题型区分，弱化层内逐题分配主张。旧 `20231101.en` 索引及召回已验收，历史 FRAMES 覆盖为 497/621（80.03%），其中直接标题为 492/621（79.23%）。
- 已完成：独立的 G0 预试 CLI、数据与排列、薄适配器、增量 journal、评分及统计。P1 的 HTTP 测试仅连接本机临时模拟服务，使用合成题和合成响应。

| 项目 | 状态 |
| --- | --- |
| P0：环境及旧代码摸底 | DONE |
| P1：G0 最小闭环实现 | DONE |
| P2：Smoke test | PROMPT_V4_PASS / 7B_RESTORED |
| P3：G0 provisional 预试 | PROVISIONAL_NUMERIC_PASS / 7B_RESTORED |
| V4 G0 正式复核 | PASS / 27_OF_200_14B_FLIPS |
| G0′ FRAMES | COMPLETE / BELOW_THRESHOLD |
| G1 正式语料 | TFDS_VERIFIED / BM25_TOP64_PASS |
| G1 证据覆盖与召回诊断 | TFDS_FRAMES_COVERAGE_PASS / RETRIEVAL_DIAGNOSIS_COMPLETE |
| G1 Reader 质量与正式判定 | PASS / 1600_OF_1600 / HUMAN_CALIBRATION_PENDING |
| V4/V5 Reader Prompt 对照 | 600_OF_600 / 7B_RESTORED |
| V4/V5/V6 Reader Prompt 配对对照 | 900_OF_900 / 300_NEW_V6 / 7B_RESTORED |
| V6 正式统一 Reader Prompt | FROZEN |
| V6 五数据集八档原序基线 | COMPLETE / 8000_SCORED / 300_V6_REUSED |
| V6 G0 正式复核 | PASS，800/800 已评分，21/200 道翻转（10.5%） |
| G2 试点扰动生成 | 44,000/44,000 唯一观测通过审计，GPU 3 共享 7B 已恢复 |
| V6 14B Judge | 16,019/16,019 判定，44,000/44,000 已映射，500 题盲评表空白，7B 已恢复 |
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
| P0 当时的正式语料候选 `wikimedia/wikipedia` `20231101.en` + Pyserini BM25 | 在本机项目、用户可见的候选数据/缓存目录和 A800 用户 NAS/缓存目录中未找到可核实的 dump、分段语料或正式索引。已检查的本机 Python 环境及 A800 `vllm061` 均无 Pyserini/Pyjnius。本机 PATH 无 Java，旧 Elasticsearch 自带 OpenJDK 15.0.1，另需核对正式锁定版本的 Java/Python 依赖。正式 G0 检索尚不可用。 |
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

## 3. P1 实现与待冻结设置

1. **训练题与检索。** 使用原始 `hotpot_train_v1.1.json`，按 qid 排序后以 seed 42 无放回采样。一次 ES `_search` 读取旧 HotpotQA 2017 索引的有序 top-8，按索引 UUID 预查身份。查询仅匹配正文，保留 ES 原始命中顺序和分数。短列表、重复 ID、重复正文和检索错误单列。预试固定标记 `provisional`。G1 后用最终确认的统一语料和 Pyserini BM25 复核正式 G0。
2. **排列与 Prompt 候选。** order_id=0 为原序，其余三次根据全局 seed、问题键和 k 派生逐题 seed 后取互异排列。两个 Reader 共享段落和排列。候选 `g0-en-v1-candidate` 引导 Reader 依据英文段落简短推理，末行只给 `Final answer: <answer>`。不提供示例，段落只标输入位置，避免原始排名或分数给出额外线索。P2 检查输出格式稳定性。
3. **解码与成本候选。** 非流式 completions，`temperature=0, top_p=1, n=1, max_tokens=256`，本机用各 Reader 的 chat template 生成并保存所提交的 token ID。256 是给简短推理与答案的候选上限，P2 检查是否截断。按各引擎配置校验上下文上限，默认 32768，完整保留段落。客户端默认超时 90 秒、并发 1，适合小批工程排查。记录 usage、客户端延迟、请求活跃时间吞吐量和缓存计数（有则记录）。两端的实际模型上限、服务版本、解码与缓存设置需核实后冻结。
4. **评分候选。** 只提取唯一的非空 `Final answer:` 末行，随后按 v2 做归一化子串 Acc，直接复用旧 HotpotQA 归一化、EM、F1。格式失败、截断、超长、异常结束、API 失败及 token 计数冲突均保留状态、不给 Acc。用四次合法 Acc 齐备的问题做翻转率分母，同时报告完整预期题数、观测数及各状态分母。格式错误先排除，以便 P2 区分协议遵守和回答质量，P2 后先定口径再跑预试。引擎 usage 缺失单列，合法答案可评分，但运行验收要求逐观测输入计数一致及输出计数齐全。
5. **恢复。** SQLite 每次尝试独立提交，保存成功缓存、历次失败及唯一观测。新配置用新目录。恢复跳过成功检索和终态生成，补未记录及 API 失败，对没有有效缓存的题重试检索。请求已抵达服务但客户端尚未提交时中断，恢复可重发该请求。结束时导出审计文件到根规则忽略的 `tokenes_r/cache/g0/<run_id>/`。

## 4. 阻塞与交接

- **已确认的预试。** P2 和 P3 的实际评分、部署和结果见第 6 节及 [P3_PROTOCOL.md](../protocol/P3_PROTOCOL.md)。
- **正式语料交接。** 新语料根目录为 PowerEdge 的 `/media/data/hnu2021/dengxin/tokenes-r/wiki-tfds-20230601.en-v1/`。用 [G1_RUNBOOK.md](../runbooks/G1_RUNBOOK.md) 续传和复跑。旧 BM25 索引在 `/media/data/hnu2021/dengxin/tokenes-r/wiki-20231101.en/natural-v1/index`，旧固定样本、检索和证据审计在 `tokenes_r/cache/g1-diagnostic-001/`。正式 G0 等待新统一索引。
- **FRAMES 复核。** [FRAMES_RUNBOOK.md](../runbooks/FRAMES_RUNBOOK.md) 给出冻结清单及 G0′ 的复核命令。G1 语料覆盖和设置选择限训练/验证与 FRAMES-dev。FRAMES-test 后续固定五折折外评估，E4 训练完全留出 FRAMES。
- **可直接复查的命令。** 以下从本机仓库根执行。完整测试和 P2 启动命令见 README。

```sh
cd /media/hnu/hnu2021/dengxin/luoyichen/kbqa
git status --short --branch
curl --noproxy '*' --fail --silent --show-error --max-time 5 http://127.0.0.1:18000/v1/models
ssh -S none -o BatchMode=yes -o ClearAllForwardings=yes -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -o ConnectTimeout=8 a800 nvidia-smi
```

### P2 资源复查（2026-12-07）

| 项目 | 已复查状态 |
| --- | --- |
| 旧 HotpotQA ES | 7.10.2，自带 Java 15.0.1。Lucene 只读打开目标分片 `segments_9`，5,233,329 条有效文档，具有 `id`、`title`、`paragraph_text` 字段。原配置无活动自定义项。旧端口 9200/9300、候选 19220/19320 未监听，`fuser` 未发现原 node.lock 使用者。 |
| 本机隔离资源 | XFS `reflink=0`，盘点可用 108,637,990,912 字节（101.2 GiB）；完整节点数据 16,993,234,944 字节（15.8 GiB），HotpotQA 索引 2.2 GiB。内存 available 488 GiB，`vm.max_map_count=1048576`、文件描述符限制 1048576。拟限速全量复制到忽略目录 `tokenes_r/cache/p2-es-001`，2 GiB JVM heap，HTTP/transport 分别绑定本机 19220/19320。 |
| 现有 A800 7B | `127.0.0.1:18000` 现有转发，`/health`、`/version`、`/v1/models` 均 HTTP 200。模型 `Qwen2.5-7B-Instruct`、vLLM 0.6.1.post1、32768 上下文。OpenAPI 的 completions 接受整数 token ID；`/tokenize` 的 20 个 ID 与本机逐个一致。现有进程使用 GPU 3，服务指标显示前缀缓存关闭、显存利用率配置 0.90。 |
| 14B checkpoint 与 NAS | 本机源目录有 18 个常规文件，总 29,551,687,354 字节，分片索引引用的 8 个 BF16 文件俱全，分片本体 27.5 GiB。远端 `/nas/luoyichen/llm_model` 和 `vllm-deploy` 的当前账号权限检查通过，未见 14B 文件或本轮目标。NAS 全局 `df` 显示约 10 PiB available，overlay 仅 2.7 GiB。系统未找到 `quota`；NAS 路径配额待确认。 |
| A800 显存与部署 | 四卡均有进程。GPU 0/1/2/3 分别空闲 35,062 / 56,042 / 63,595 / 1,936 MiB。GPU 2 有一个使用约 17.2 GiB 的进程。候选 14B 为 GPU 2、TP=1、BF16、32768 上下文、最多 4 个调度序列、0.60 显存预算（约 47.6 GiB）。远端 8003、本机 18001 未监听。已只读核对安装的 vLLM 支持部署参数，实际服务初始化仍待运行验证。 |

P2 样本按 qid 排序后用 seed 42 采 5 条。实际清单位于 `/tmp/tokenes-r-p2-audit.D1rVbH/sample-5.json`。按清单顺序的 qid 为 `5ae4ddfc55429960a22e0202`、`5a7cbd8c554299683c1c635e`、`5a73cc7c55429908901be339`、`5a8dc242554299653c1aa154`、`5a8ad35d55429950cd6afba1`。源 SHA-256 与 P0 一致。

### P2 单卡切换复查（2026-12-08）

- 用户指定 GPU 3 用于 14B。复查时 7B 仍监听远端 8002，GPU 3 只剩 1,936 MiB。tmux 会话为 `qwen25-8002`，pane 内 7B 进程使用 `CUDA_VISIBLE_DEVICES=3` 及 `/nas/luoyichen/miniconda3/envs/vllm061/bin/python`。A800 已检查的 Conda 目录只发现 `vllm061`，版本为 vLLM 0.6.1.post1+cu118 和 Torch 2.4.0+cu118。
- NAS `df` 仍显示约 10 PiB available，A800 目标 checkpoint、暂存目录和 14B 运行目录尚不存在。已记录旧 7B 原运行参数、专用 14B tmux 启动命令和同卡恢复流程。
- 本机旧 ES 端口仍未监听，也未见旧节点进程或数据锁使用者。尚未启动服务、迁移权重、切换 GPU 3 或发送生成请求。

## 5. P2 预检与实验记录

### 2026-12-08 — 实际 preflight

`git rev-parse HEAD origin/main` 与 `git ls-remote --exit-code origin refs/heads/main` 均退出 0，三者一致为 `0b56d7730078ae50fe61308347dbb857c405c50d`。启动时 `tokenes_r/` 无工作区改动，其他实验已有改动。审计目录为 `tokenes_r/cache/p2-smoke-001-preflight/`，保存只读命令、输出、完整哈希清单、两个 release JSON、`reader-releases.env` 和预检状态。主运行目录 `tokenes_r/cache/g0/p2-smoke-001/` 尚未创建。

| 检查 | 实测 |
| --- | --- |
| 本机 ES 空间与隔离 | `df -B1` 可用 108,623,347,712 字节（约 101.2 GiB），超过 20 GiB。原节点目录 16,993,234,944 字节，预期 HotpotQA 索引目录 UUID `-haaVa3LTPuOLKELkUdPgQ` 存在。`ps` 未发现 Elasticsearch Java 进程，`lslocks` 未发现相关锁，原 `node.lock` 的 `fuser` 退出 1。旧 9200/9300、候选 19220/19320 均无监听，目标 `tokenes_r/cache/p2-es-001` 不存在。隔离实例的实际 ES UUID、健康和文档数待创建后验收，预期 5,233,329 篇。 |
| A800 NAS | `/nas` 为火山引擎 NFSv4.1，根目录、用户目录、模型目录返回相同全局 `statfs`，全局可用 11,175,864,905,498,624 字节。以用户授权的 `sudo` 验证 UID 0 后，只读 `quotactl(Q_GETQUOTA, uid=1000)` 对挂载路径返回 `Block device required`，对 NFS 挂载源返回 `No such file or directory`。未找到 `quota` 或可用的火山引擎本机管理配置，ECS 和 VCI 的 IAM 角色列表查询均超时。NAS 客户端尚未取得目录配额，不能确认 35 GiB 条件。14B 的远端暂存、最终模型和运行目录均不存在。 |
| GPU 3 与现有 7B | GPU UUID `GPU-054875b6-b967-b153-269d-0f3ea92a6b65`，PCI `00000000:C7:00.0`，总 81,251 MiB，空闲 1,936 MiB。`qwen25-8002:0.0` pane PID `2024036` 同时为远端 `0.0.0.0:8002` 监听进程，CUDA 子进程 `2024126` 持有 NVIDIA 设备。本机旧 SSH PID `3516843` 监听 18000。`GET /health`、`/version`、`/v1/models` 均 HTTP 200，模型 `Qwen2.5-7B-Instruct`，vLLM 0.6.1.post1，32768 上下文。远端 8003 和本机 18001 空闲。 |
| 7B 原样恢复依据 | 活动 pane 的 `/proc` 参数、`/nas/luoyichen/qwen25-8002.log` 和 `/metrics` 相符。BF16、TP=1、32768 上下文、显存配置 0.90、swap 4 GiB、最多 256 序列、前缀缓存关闭、默认图模式，请求日志开启。脚本 `/nas/luoyichen/vllm-deploy/start-qwen25-7b.sh` 配置的是约 0.4033 显存利用率及关闭请求日志。恢复使用下方与活动进程一致的参数。两地 `config.json`、权重分片索引和两个 tokenizer 文件 SHA-256 一致。 |
| 本机 14B checkpoint | `/media/hnu/LLM/Qwen2.5-14B-Instruct` 的分片索引覆盖 8 个 BF16 分片，共 29,540,134,000 字节，索引 `total_size` 所计张量 29,540,067,328 字节。18 个文件均用 `find ... -print0 \| LC_ALL=C sort -z \| xargs -0 -r nice -n 10 ionice -c3 sha256sum` 逐文件校验，退出 0。完整 `qwen25-14b-local.sha256` 清单的 SHA-256 为 `8359652d24cac4a85fc5a0aa9048c6bc1010b470c74e4e19fb35afa0e58358b7`。远端逐文件校验和 14B 实际 engine/tokenizer 核对均待执行。 |

7B 原样恢复命令从 A800 执行。运行前沿用 runbook 对 GPU、端口和会话的占用检查，恢复后核对 A800 8002 与本机 18000 的健康、版本、模型和缓存设置。

```bash
p2_log="$(mktemp /nas/luoyichen/vllm-deploy/qwen25-8002-p2-restore.XXXXXX.log)"
tmux new-session -d -s qwen25-8002 -c /home/luoyichen \
  "exec env CUDA_VISIBLE_DEVICES=3 /nas/luoyichen/miniconda3/envs/vllm061/bin/python -m vllm.entrypoints.openai.api_server --model /nas/luoyichen/llm_model/Qwen2.5-7B-Instruct --served-model-name Qwen2.5-7B-Instruct --host 0.0.0.0 --port 8002 >> '$p2_log' 2>&1"
```

此轮两个阶段共用下列 release 字符串。7B 的身份摘要覆盖已比对的模型文件和活动部署配置。14B 的身份摘要覆盖本机完整 checkpoint 清单和 runbook 指定的目标部署配置，实际一致性须在迁移、部署后复查。

```sh
export G0_7B_RELEASE=qwen25-7b-p2-sha256:1acc0527705e0d5a8588581d85bf92ed427ec4de7f21566ee153ff34d38301a4
export G0_14B_RELEASE=qwen25-14b-p2-sha256:8db24b1e790d1fbce245500480bce7515ad65ceb57b64c439bc33d6ad0be9bc3
```

### 首轮实际生成与验收

| Reader | 完整题数 | 有效观测数 | 原序 Acc | 扰动 Acc | 翻转题数 / 翻转率 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-14B-Instruct | 0/5 | 1/20 | 1/1 | — | —（分母 0） | ENGINE_FAILURE |
| Qwen2.5-7B-Instruct | 5/5 | 20/20 | 2/5（40.0%） | 8/15（53.3%） | 1/5（20.0%） | STAGE_PASS |

7B 主观测 20 条均为 `ok`，`finish_reason=stop`，生成失败、格式错误、截断和 token 不一致均为 0。20 次实际输入共 16,972 token（每条 736–996，均值 848.6），逐条等于引擎 `prompt_tokens`。输出共 1,376 token（每条 5–242，均值 68.8）。引擎未报告逐请求缓存 token。

| 7B 分组 | 有效分母 | Acc | EM | F1 |
| --- | ---: | ---: | ---: | ---: |
| 原始 BM25 | 5 | 0.4000 | 0.4000 | 0.5333 |
| 其余排列 | 15 | 0.5333 | 0.5333 | 0.6667 |
| 全部 | 20 | 0.5000 | 0.5000 | 0.6333 |

7B 主命令 wall time 35.02 秒，客户端请求活跃时间 23.549 秒，实测 0.849 请求/秒、58.43 输出 token/秒。逐请求延迟均值 1.177 秒、中位数 0.963 秒、P95 2.233 秒、范围 0.392–3.254 秒。五题检索客户端均值 0.166 秒。按本次 7B 活跃请求速率计算，800 次生成约 15.7 分钟，仅用于估算该服务的请求时间。

运行目录 `tokenes_r/cache/g0/p2-smoke-001/`，代码提交 `529bed7f7304e1a38a02dc12b624a586f8429b0f`，配置指纹 `0d3940bedf2fe0280ef25faff0c727ea0b60fe353414c5c8d094de4ab348cf6c`。文件保存固定数据清单、top-8、排列、完整 messages、提交 token ID、原始答案、逐题结果与 SQLite 尝试历史。独立复核见审计目录 `7b-independent-audit.json`，使用原始 train 的 gold 复算 20 条 Acc/EM/F1，并验证每题原序加三种互异排列和完整题分母。

`bash tokenes_r/cache/p2-smoke-001-preflight/observe.command.sh --resume --only-reader 7b` 退出 0，wall time 10.29 秒，前后 SQLite 尝试行哈希一致，维持 5 条检索与 20 条生成。ES 主分片查询计数从基线 1 升至 6，恢复与诊断后仍为 6。`python3 tokenes_r/cache/p2-smoke-001-preflight/diagnose-one.py tokenes_r/cache/g0/p2-smoke-001 7b` 退出 0，固定首题 `5ae4ddfc55429960a22e0202` 的原序诊断耗时 2.151 秒，输入/输出 799/156 token，响应文本、抽取答案、评分、token 数和完成原因与主观测相同。请求和原始响应分别保存在运行目录 `diagnostics/7b-request.json` 和 `diagnostics/7b-response.json`，主 SQLite 哈希未变。

### 14B 实际运行与故障

- 用户授权暂停共享 7B 后，核对同一 GPU UUID、无运行或排队请求、旧 pane PID `2024036` 和 8002 监听。A800 在 `2026-12-08 02:26:28 JST` 停止旧进程，GPU 3 清空后按 runbook 启动 14B。14B PID `2772201`，vLLM `0.6.1.post1+cu118`、Torch `2.4.0+cu118`、XFormers `0.0.27.post2+cu118`、Triton `3.0.0`。BF16、TP=1、上下文 32768、批 token 上限 32768、最多 4 序列、显存配置 0.60、swap 0、eager 及前缀缓存开启，能与预先固定的 release 逐项匹配。就绪时 GPU 3 实测 45,578 MiB 已用、35,673 MiB 空闲。远端 8003 和本机专用 18001 均只监听 loopback。`GET /health`、`GET /version`、`GET /v1/models`、引擎指标和合成消息的 31 个 `/tokenize` IDs 复核通过。
- `bash tokenes_r/cache/p2-smoke-001-preflight/observe.command.sh --resume --only-reader 14b` 使用原 `config_id`，wall time 69.18 秒，退出 2。SQLite 仍只有五次成功检索，ES 主分片查询数保持为 6（含基线 1）。40 个主观测键均落盘，7B 与 14B 在 20 个对应键上的段落 IDs、原始排名、完整 messages 和实际提交的 token ID 序列逐个相同。
- 14B 20 次主尝试中，首题原序一条有效，独立复核 Acc、EM、F1 均为 1，输入 799 token 与引擎一致，输出 125 token，`finish_reason=stop`，耗时 5.606 秒（该条 22.30 输出 token/秒）。其余 19 条为 `api_error`（HTTP 500 两条，连接重置 17 条），无可验证的引擎 token、答案或评分。完整题分母 0，翻转率未定义。全部尝试活跃时间 58.439 秒，0.342 尝试/秒，客户端延迟均值 2.922 秒、中位数 0.110 秒、P95 7.860 秒、最大 50.683 秒，含失败。缺少 19 条输出计数，无法估计稳定输出吞吐。14B 诊断和完成态恢复去重检查因引擎退出未执行。
- vLLM 日志先在 XFormers 的 `PagedAttention.forward_prefix` 路径报 Triton CUDA `device kernel image is invalid`，随后异常处理向 `/tmp` 写输入转储时触发 `Errno 28`，API 进程退出。根盘只剩 81,920 字节。尚未核实 CUDA kernel image 无效的具体兼容性原因。[vLLM 0.6.1 XFormers 实现](https://github.com/vllm-project/vllm/blob/v0.6.1/vllm/attention/backends/xformers.py)

### 清理、恢复与结论

- 14B 异常退出后，保护脚本尝试恢复 7B，状态为 `recovery_failed`。随后只将本轮 4,723,826,688 字节的 `/tmp/err_execute_model_input_20261207-172911.pkl` 移至 A800 私有审计目录 `/nas/luoyichen/vllm-deploy/tokenes-r-p2-gpu3-switch-001/`，核对大小一致，容器盘恢复到 4,724,019,200 字节可用。按原参数启动 `qwen25-8002`，新 PID `2773422`，原远端 8002 与本机 18000 在 `2026-12-08 02:33:02 JST` 复核健康 HTTP 200。旧 7B 模型、vLLM 版本、缓存配置和合成输入 token IDs 与切换前一致。7B 恢复日志为 `/nas/luoyichen/vllm-deploy/qwen25-8002-p2-restore.HsOrbs.log`。
- 本次专用 18001 转发已取消，随后以 `ssh -S <本轮 control> -O exit a800` 关闭专用连接，远端 8003、本机 18001 均无监听。原 `18000:localhost:8002` 转发和私有 ES 19220 在线。ES、权重、数据、SQLite、诊断和所有日志均保留。14B 全启动和故障日志保存在 `tokenes_r/cache/p2-smoke-001-preflight/14b-vllm-full.log`，独立审计为 `14b-independent-audit.json`，恢复核验为 `7b-restored-service.json`、`7b-restored-remote.log` 及 `manual-7b-recovery.log`。
- **P2 未通过（14B 推理故障）。** 检索 5/5、有效主观测 21/40、同输入诊断 1/2。禁止用 14B 的部分成功记录估计完整题翻转率。200 题 G0、G1 和 G2 均未启动。

正式 G0 配置暂不冻结。NAS 重试已验证 14B 关闭前缀缓存的运行方式及故障转储隔离。14B 的 5 条格式失败保留原始输出和评分状态。下一轮宜先定稿更明确要求换行的共享 Prompt，并在独立 run 中用固定样本验证，保持 `temperature=0`、`top_p=1`、`max_tokens=256`、并发 1 和完整题翻转率候选口径。当时计划使用 Wikipedia `20231101.en` 与 Pyserini BM25 复核正式 G0，另行确认 200 题清单及 14B 翻转率初定 10% 门槛。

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

### 2026-12-07 — 完成 P1 最小闭环与 CPU 验证

- 用户已批准 P1 和七项工程设置，已记入 PLAN.md。新增 `data.py`、`adapters.py`、`evaluate.py`、`storage.py`、`g0.py` 和 `tests/test_g0.py`。旧预测和历史结果未触碰。
- 在本机 Python 3.12.13 环境通过 `python -m pip install --only-binary=:all: --target /tmp/tokenes-r-p1-deps.s6ohAo ujson==5.10.0` 安装隔离依赖，退出 0。本机环境实测 `ijson 3.5.0`、`transformers 5.12.0`、`tokenizers 0.22.2`。
- 从仓库根执行 `CUDA_VISIBLE_DEVICES='' PYTHONPATH=/tmp/tokenes-r-p1-deps.s6ohAo /media/data/conda/dengxin/vllm/bin/python -m unittest discover -s tokenes_r/tests -v`，10 项测试通过，退出 0。两套真实 tokenizer 均只在本机 CPU 上离线加载，对同一合成消息各得到 20 个输入 token。
- 以同一解释器执行 `-m tokenes_r.g0 sample --train-file raw_data/hotpotqa/hotpot_train_v1.1.json --sample-size 200`，退出 0。读取 90,447 条训练记录，样本 200 个唯一 qid，无空归一化 gold，源哈希与 P0 一致。清单输出 `/tmp/tokenes-r-p1-audit.iqpIFP/sample-200.json`，用于核对采样实现。
- 以同一解释器在 `CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONPATH=/tmp/tokenes-r-p1-deps.s6ohAo` 下执行 `/tmp/tokenes-r-p1-final.puzd6Y/mock_http.py`，退出 0。脚本用两道合成题、两套本地 tokenizer 和临时回环 HTTP 服务执行 CLI。检索 2 次，原序与扰动共 8 种上下文，两个模拟 Reader 各 8 条观测且输入 token 计数全匹配。同配置恢复退出 0、无新增请求，修改顺序种子恢复按预期退出 1。汇总位于 `/tmp/tokenes-r-p1-final.puzd6Y/mock-run/summary.json`。这些数字仅是接口测试结果。
- `git check-ignore -v tokenes_r/cache/g0/p2-smoke-001/run.sqlite3` 退出 0。P1 没有访问实际 ES 或 Reader 服务、占用 GPU、迁移权重或启动正式实验。下一步为第 4 节的 P2 环境核实和 README 的 `g0_smoke` 命令。

### 2026-12-07 — P2 只读复查与部署准备

- `ss -ltnp`、`du -sB1`、`df`、`xfs_info`、`lslocks`、bundled Java 启动的 P0 `ReadIndex.java` 均完成。原 node.lock 的 `fuser` 退出 1，符合没有发现使用者的预期。ES 尚未启动。
- 经 `ssh -S none -o BatchMode=yes -o ClearAllForwardings=yes -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -o ConnectTimeout=8 a800` 读取 NAS 目录、vLLM 环境、进程、端口和 `nvidia-smi`，检查退出 0。通过现有 7B 转发的只读接口和合成消息 `/tokenize` 检查均退出 0。
- `python -m tokenes_r.g0 sample --train-file raw_data/hotpotqa/hotpot_train_v1.1.json --sample-size 5` 退出 0。用 `bash -n` 检查 P2 操作清单和 README shell 片段，均通过。在 `/tmp` 用合成文件验证 `rsync --dry-run` 参数，退出 0。实际 HotpotQA UUID 以连字符开头，README 改为 `--index-uuid="${G0_ES_INDEX_UUID:?}"`，已验证 argparse 解析。
- 以 GPU 屏蔽环境复跑 `python -m unittest discover -s tokenes_r/tests -v`，10 项通过，退出 0。`git diff --check -- tokenes_r` 退出 0。确认 ES 副本和 Smoke 产物路径都命中 Git 的 `cache/` 忽略规则。
- 未复制索引、写入远端 NAS、启动服务、分配 GPU 或发送生成请求。待专项确认后依次执行 [P2_RUNBOOK.md](../runbooks/P2_RUNBOOK.md) 的资源步骤和 5 题 Smoke。40 条主观测与两次同输入诊断分别记录，正式 G0 的配置建议待实测。

### 2026-12-08 — 按 GPU 3 准备分阶段 Smoke

- 通过 A800 的 `nvidia-smi`、`ss`、`tmux list-panes`、`/proc` 启动参数及 Conda 环境版本核对 GPU 3 与现有 7B。各检查退出 0。按用户指定的 GPU 3 修订部署清单，记录 7B 身份确认、14B 专用 tmux 及恢复 7B 的命令。
- 增加 `--only-reader`。两次执行共用一个配置指纹和检索缓存，第一段汇总保留 14B 待补观测，第二段补齐。CPU 模拟 CLI 测试验证同一题只检索一次、两端发送相同排列、分阶段均只请求选定 Reader。
- 从仓库根执行 `CUDA_VISIBLE_DEVICES='' PYTHONPATH=/tmp/tokenes-r-p1-deps.s6ohAo /media/data/conda/dengxin/vllm/bin/python -m unittest discover -s tokenes_r/tests -v`，11 项通过，退出 0。操作清单与 README 的 shell 片段通过 `bash -n`，`git diff --check` 退出 0。
- 实际 Smoke 仍为 0/40，重复诊断 0/2。下一步待确认 ES、迁移及 7B 切换窗口，随后执行 `g0_smoke --only-reader 7b` 和 `g0_smoke --resume --only-reader 14b`。

### 2026-12-08 — 执行 P2 只读预检

- 按六份项目文档执行第 5 节预检。`git ls-remote`、本机 ES 资源、A800 SSH、7B 端点、14B 源文件逐文件 SHA-256 检查均完成。用户授权的 A800 `sudo` 可用，目录配额查询仍无结果。
- 下一步取得目标目录和适用上级路径的 FileNAS 只读配额及使用量证据。通过后执行 [P2_RUNBOOK.md](../runbooks/P2_RUNBOOK.md) 第 1 节，先核实隔离 ES 的 UUID 和文档数，再继续后续阶段。

### 2026-12-08 — 用户确认继续 P2 资源步骤

- 用户确认直接尝试迁移本机已有 14B checkpoint，迁移失败时按实际错误排查 NAS 空间。本次只调整 NAS 执行前提，记录保留 35 GiB 目录配额未独立核实的事实。未获得 7B 停机及 GPU 3 切换窗口。
- 启动前以 `git ls-remote` 对照 GitHub `main` 的 `529bed7f7304e1a38a02dc12b624a586f8429b0f`，本机可用空间 108,621,000,704 字节，复查旧 ES 锁无使用者、相关端口空闲、隔离目标不存在。开始按 [P2_RUNBOOK.md](../runbooks/P2_RUNBOOK.md) 第 1 节建立隔离 ES。
- 隔离复制与启动命令保存于 `tokenes_r/cache/p2-smoke-001-preflight/es-copy-and-start.command.sh`，对应日志 `es-copy-and-start.log`。限速 32 MiB/s，rsync 共传 16,992,010,127 字节，复制和启动命令耗时 559.60 秒，退出 0。旧节点数据文件指纹和锁复查通过。
- `bash tokenes_r/cache/p2-smoke-001-preflight/es-acceptance.command.sh` 退出 0。运行目录 `tokenes_r/cache/p2-es-001/`，ES 7.10.2、JVM heap 2 GiB、可用处理器 2、PID 3748680。集群 `tokenes-r-p2-001`，集群 UUID `ga3niZU2SQqfRMGx0sztrw`，`hotpotqa` UUID `-haaVa3LTPuOLKELkUdPgQ`，健康 yellow，文档数 5,233,329，HTTP 19220 和 transport 19320 仅监听 `127.0.0.1`。旧 9200/9300 无监听。独立保存各 HTTP 核验结果和检索计数基线。旧数据目录未启动。
- 本机 `python -m tokenes_r.g0 sample --train-file raw_data/hotpotqa/hotpot_train_v1.1.json --sample-size 5` 再次确认固定 qid 和源哈希，输出 `fixed-sample.json`。现有 7B 的合成消息 `/tokenize` 与本机逐个匹配 31 个 ID，证据 `7b-live-tokenizer-and-service.json`。以上操作均未发送生成请求。
- `bash tokenes_r/cache/p2-smoke-001-preflight/migrate-14b.command.sh` 以 50 MiB/s 上限启动，实际约 0.6 MiB/s，119.63 秒后只对本轮 rsync 发送进程发 SIGINT，退出 20。日志为 `nas-transfer.log`。从 A800 查询 Qwen 官方 ModelScope 文件元数据，18 个文件的 SHA-256 全部与本机清单一致。分片固定提交的 4 MiB Range 试读返回 HTTP 206，实测约 10.1 MiB/s。按用户允许的直接下载方式，在 A800 从固定文件提交下载到原 NAS 暂存目录，限速 50 MiB/s，按本机 SHA-256 验证并发布。证据为 `modelscope-public-file-manifest.json` 和 `modelscope-range-test.log`。[官方模型文件](https://modelscope.cn/models/Qwen/Qwen2.5-14B-Instruct/files)
- `bash tokenes_r/cache/p2-smoke-001-preflight/modelscope-transfer.command.sh` 首次在 A800 Python 3.10 遇到 `hashlib.file_digest` 不可用，退出 1，未发布。改用分块 SHA-256 后复用 76,021,760 字节断点，分片提交固定为 `e86bd182eee93ec574df17f77bb9c385b72410fe`，其余文件用清单中对应提交。重试实测 1,276.54 秒，退出 0。SSH 输出曾间歇延迟，远端暂存文件监测确认下载持续。按本机清单匹配 18/18 文件，共 29,551,687,354 字节，校验后原子发布到 `/nas/luoyichen/llm_model/Qwen2.5-14B-Instruct`。证据为 `modelscope-transfer.log`、`modelscope-transfer.retry.log`、`nas-progress-polls.log` 和 `nas-acceptance.log`。
- NAS 验收后确认现有 7B 的运行、排队和 swap 请求均为 0。执行 `bash tokenes_r/cache/p2-smoke-001-preflight/observe.command.sh --only-reader 7b`，输出 `tokenes_r/cache/g0/p2-smoke-001/`，候选 Prompt `g0-en-v1-candidate`、并发 1、温度 0、`top_p=1`、`max_tokens=256`、超时 90 秒。7B 阶段命令日志为 `7b-main.log`。
- 7B 主命令、`python3 .../verify_observations.py --stage 7b .../p2-smoke-001`、同配置恢复与单独诊断均退出 0。实际成绩、完整题分母、延迟与吞吐见第 5 节。恢复和诊断前后的 SQLite 快照、ES 查询统计及阶段汇总均已保存。等待用户明确批准 7B 停机和 GPU 3 切换窗口。
- 完成 7B 验收后，A800 只读复查退出 0。GPU 3 UUID 和现有 7B 的 PID 2024036、tmux 会话、8002 端口均与执行前相同，卡上仍余 1,936 MiB，8003 空闲。核对日志为 `a800-before-switch-readonly.log`。现有 7B 继续在线。
- 用户明确授权现在切换。`authorized-switch-preflight.log` 记录停机前检查，确认同一个 7B PID、GPU 3 UUID、端口和空队列。为应对 SSH 连接波动，在 A800 以专用 tmux 执行切换与恢复保护，停止前完成脚本语法和只读检查。14B 使用原 runbook 的启动参数，15 分钟保护到期或 14B 提前退出时走原 7B 恢复流程。
- 14B 服务身份、分词和第一条生成通过，后续前缀缓存路径使引擎崩溃。原 7B 经保存本次故障转储和手动启动后通过恢复验收。故障、已落盘数据和正式 G0 的候选调整见第 5 节。

### 2026-12-08 — NAS 隔离重试准备

- 用户要求仅清理确认可安全处理的系统盘残留，将本轮 14B 可写路径移至 NAS，并明确授权再次切换 GPU 3。A800 容器盘实测 4,723,216,384 字节可用，用户缓存 `.cache`、`.triton` 各扫描到 65,536 和 53,248 字节。只清理上轮 14B 的遗留 IPC socket，容量无可测变化。前一轮故障转储继续保留在 NAS。
- A800 新运行目录 `/nas/luoyichen/vllm-deploy/tokenes-r-p2-14b-002`。合成异常的转储与 Python 临时目录探针均落在 NAS。新的 14B release 关闭前缀缓存和独立前端进程，固定上一轮已经校验的权重。保持原样题、共享检索、Prompt 和解码。
- 新运行目录 `tokenes_r/cache/g0/p2-smoke-nas-002`，配置 `192567103d777244a64064855cf04a1a9365698968717cda1142d98de138abbe`。仅继承原运行的 5 条已验证检索、20 条有效 7B 主观测和 1 次单独 7B 诊断。原 14B 失败记录完整保留在原 run。11 项既有 CPU 测试通过。本轮 A800 运行文件与审计副本保存在 NAS，PowerEdge 使用既有本机 ES 与样本数据。
- 遗留 socket 清理命令的初次 `awk` 引用报错。随后的 A800 `ss -xalH` 复查确认该旧地址无活动 socket，原 7B 健康。没有删除旧数据或缓存目录。

### 2026-12-08 — NAS 重试实际结果

- 采用 `tokenes_r/ops/p2_nas_reader.py`。包装器核对 vLLM 源 SHA-256 后，只对该 14B 进程重定向硬编码的异常转储路径，保持共享 vLLM 安装原样。14B 临时目录、缓存、日志、故障转储均位于其 NAS 运行目录。新 release 为 `qwen25-14b-p2-nas-sha256:642bedea72fba5f5e03ad312865b89e29f85559fe67224f779177810f5cc7a6a`。GPU 3、TP=1、BF16、32768 上下文、最多 4 序列、显存配置 0.60、swap 0、eager。实际 14B PID `2775711`、前缀缓存关闭、vLLM `0.6.1.post1`，31 个合成输入 token IDs 与本机相符。部署和检查命令保存在 `tokenes_r/cache/p2-nas-retry-002/`。
- `python -m tokenes_r.ops.seed_p2_retry tokenes_r/cache/g0/p2-smoke-001 tokenes_r/cache/g0/p2-smoke-nas-002 --release-14b <上述 release>` 已验证。新旧运行来源随导入的检索和 7B 记录逐条保存。`bash tokenes_r/cache/p2-nas-retry-002/observe.command.sh --resume --only-reader 7b` 退出 0。`--resume --only-reader 14b` 实际生成及完成态去重核对均退出 2，原因是已保存的格式失败。后者、独立诊断与 7B 恢复检查前后的 SQLite 快照相同。ES 主分片查询计数始终为 6（包含 1 次基线），两轮实验合计只有 5 次有效检索。
- 14B 20 个请求全部完成，API 失败、截断、引擎 token 不一致均为 0。两 Reader 在 20 个对应输入上的段落 ID、原始次序、完整 messages 和 token ID 序列相同。14B 输入总计 16,972 token，输出总计 1,482 token。5 条 `format_error` 的 `Final answer:` 与推理出现在同一行，按既有协议保留原始输出且不给 Acc。具体记录见 `format-audit.log` 和 `independent-audit.json`。
- 14B 有效 15/20，Acc、EM、F1 均为 13/15（86.67%）。原序有效 3 条，三项均为 2/3。扰动序有效 12 条，三项均为 11/12。完整题 3/5，翻转 1/3（33.33%）。7B 复用首轮 20/20，有效完整题 5/5，翻转 1/5，质量与成本沿用首轮。14B wall time 54.09 秒、活跃请求时间 43.320 秒、0.462 请求/秒、34.21 输出 token/秒。逐请求平均 2.166 秒、中位 1.797 秒、P95 3.844 秒、最大 5.266 秒。
- 14B 同输入诊断单列保存，耗时 3.148 秒，799 输入和 125 输出 token。原始响应全文、最终答案、评分、token 数和完成原因均与对应主观测一致。诊断总数 2/2（7B 复用首轮诊断），主观测 35/40 有效。P2 因 5 条格式失败仍未通过，200 题 G0、G1 和 G2 未启动。
- A800 保护脚本正常停止 14B，并按原配置恢复 `qwen25-8002`，新 PID `2776323`。远端 8002、本机 18000 均验证可用，版本、模型和分词结果与切换前一致。本轮 18001 转发和专用 SSH 已关闭。A800 容器盘恢复后实测仍可用 4,722,978,816 字节，14B 实际运行未产生额外异常转储。
- 两轮工作站运行记录和日志归档到 `/nas/luoyichen/vllm-deploy/tokenes-r-p2-14b-002/client-audit/`，校验两轮 SQLite、重试汇总、独立审计、恢复日志和首轮故障日志共 6 个关键文件。14B 原生服务日志和 7B 恢复日志也保存在 NAS。验收摘要位于 `tokenes_r/cache/g0/p2-smoke-nas-002/summary.json`，本机复核目录为 `tokenes_r/cache/p2-nas-retry-002/`。

### 2026-12-08 — 开始最终答案格式复验

- 用户要求单独开 `p2-smoke-prompt-003`，从 `p2-smoke-nas-002` 只复用固定 5 题、有效检索和段落排列。两 Reader 重新生成，按既有规则使用 GPU 3 切换保护，14B 使用 NAS 隔离且继续关闭前缀缓存。本轮 200 题 G0 不启动。
- 5 条旧 14B 格式失败均正常 `stop`，各为 33–61 个输出 token。`5a7cbd8c554299683c1c635e` 的 order 0、2、3 以及 `5a8dc242554299653c1aa154` 的 order 0、3 都把 `Final answer:` 接在推理句末。旧 Prompt 把格式模板作为行内示例。新共享 Prompt `g0-en-v2-final-line` 明示另起一行，将格式模板单独展示并要求它是最后一行。提取和评分口径保持原样。
- `p2-smoke-prompt-003` 的 v2 Prompt 7B 主命令退出 2，20 个请求均正常结束并匹配 token，10 条有效。7 条把答案标记放在解释前面，3 条未给标记。保留本轮结果，未送 14B。回到旧 Prompt 完整句式，只追加要求推理之后换行且在答案后停止，记为 `g0-en-v3-final-line`，独立运行 `p2-smoke-prompt-004`。
- 新 run 配置指纹 `12cc8035240a835639602a1491a3e1485954140686628752cfd76b3a5626c19b`。与 `p2-smoke-nas-002` 对比，配置只变更 Prompt 和源码指纹。同样的 5 题、5 个完整检索和 20 个排列均已逐项核对，预测及诊断均重新生成。前两轮 P2 的 24 个文件 SHA-256 保持一致。11 项 CPU 测试通过，运行前的 shell 语法与 Git diff 检查通过。
- `bash tokenes_r/cache/p2-prompt-004/observe.command.sh --resume --only-reader 7b` 退出 0，20/20 条有效，全部正常 `stop`、输入计数匹配、无截断。独立复算 Acc/EM/F1 分别为 0.60/0.60/0.70，完整题 5/5，翻转 2/5。主命令 37.98 秒，活跃请求 27.354 秒，约 0.731 请求/秒，输出 1,675 token。同命令恢复退出 0，SQLite SHA-256 一致。同输入诊断退出 0，818/118 输入/输出 token，响应全文、答案、评分和 token 数均一致。证据位于 `tokenes_r/cache/p2-prompt-004/`。
- 复验前 ES 19220 探针返回连接拒绝（curl 退出 7）；两次主运行使用缓存，最新 SQLite 仍恰有 5 条导入检索。A800 仅创建本轮私有 NAS 路径和测试转储，包装器哈希校验、CPU 隔离探针及 GPU 3 切换脚本的 `--check` 均通过。14B 未启动，共享 7B 仍在线。
- 用户明确授权本轮切换 14B。使用 `bash tokenes_r/cache/p2-prompt-004/observe-14b-with-restore.command.sh` 执行，启动前重新校验 7B 进程、监听端口和空队列。既有保护脚本会在完成、故障或 15 分钟窗口到期时恢复共享 7B。
- `p2-smoke-prompt-004` 的 14B 主命令 50.15 秒，退出 2，20 个请求均正常 `stop`，13/20 条有效，7 条 `Final answer:` 仍接在推理后面，其中包含旧的 5 个失败键。40 个主观测的输入 token 匹配，两个 Reader 的 20 对实际输入一致，无基础设施失败或截断。SQLite 恢复与诊断前后哈希一致，单独复测的原始文本、末行、分数与 token 一致。独立审计只有 14B 分母不完整一项，P2 为 33/40，14B 完整题 2/5，不能冻结 P3。
- 为进一步消除答案提前或同行的歧义，候选 `g0-en-v4-two-lines` 用 `Reasoning:` 和 `Final answer:` 两行的零样本模板明确先后关系。仅变更输出结构指令，保留简短推理、严格末行评分、原输入与部署参数。在独立 run `p2-smoke-prompt-005` 验证。
- 004 使用 GPU 3、关闭前缀缓存的 14B，31 个合成分词 ID 与本机逐个一致。在窗口结束时 14B PID `2841937` 与专用 18001 转发关闭，原 7B 由保护脚本恢复为 PID `2842468`。7B health HTTP 200，模型、版本及合成分词通过复核。记录位于 `cache/p2-prompt-004/recovery.log` 和 `7b-restored-service.json`。
- 005 配置指纹 `967bce0adddf72647ba0d64d209047f0ccf41cad6f35405e56137792ee5d7333`。继续从 NAS 002 只继承 5 条检索与 20 种原排列，同时复核原有两个 run 的 24 个文件哈希。7B 主命令退出 0，20/20 合法、无截断且输入 token 全匹配，独立重算无问题。完整题 5/5，翻转 1/5，Acc/EM/F1 分别为 0.70/0.45/0.5702。主命令 30.32 秒、活跃请求 19.734 秒、输出 824 token。恢复退出 0 且 SQLite 哈希一致，同输入复测全文、评分和 token 均一致。11 项 CPU 测试通过。14B 正等待另一次切换确认。

### 2026-12-08 — V4 14B 复验授权与启动

- 用户明确授权本轮 GPU 3 切换。从 `p2-smoke-prompt-005` 恢复，只补 14B 的 20 条主观测和 1 次同输入诊断，保留已验收的 7B 记录、检索及排列。运行 `bash tokenes_r/cache/p2-prompt-005/observe-14b-with-restore.command.sh`，使用 NAS 005 私有路径、关闭前缀缓存和 15 分钟恢复保护。保留 V4 Prompt 和严格评分，单独对照唯一 `Final answer:` 标记的诊断可解析比例。本轮不启动 P3。

### 2026-12-08 — V4 验收结果与两种解析对照

**P2 验收通过。** 本轮只补 14B，用的是同一 V4 配置指纹 `967bce0adddf72647ba0d64d209047f0ccf41cad6f35405e56137792ee5d7333`。

| Reader | 正常返回与 token 匹配 | 严格可解析 | 宽松可解析 | 两者提取答案相同 |
| --- | ---: | ---: | ---: | ---: |
| 7B | 20/20 | 20/20 | 20/20 | 20/20 |
| 14B | 20/20 | 20/20 | 20/20 | 20/20 |
| 合计 | 40/40 | 40/40 | 40/40 | 40/40 |

- 严格评分读取唯一合法非空末行。宽松诊断接受全文恰好一次精确字面标记 `Final answer:`，取其所在行中标记之后的非空内容，允许前面有同行推理。宽松规则多解析 0 条，40 条答案逐字一致。V3 的 7 条 14B 格式错误所在观测键在 V4 均严格通过。宽松结果单独保存，未写回原始输出、SQLite、逐题评分或汇总。
- 独立验收命令 `python3 tokenes_r/cache/p2-prompt-005/verify_observations.py tokenes_r/cache/g0/p2-smoke-prompt-005 --stage 14b` 退出 0。SQLite 恰有 5 条导入检索、40 个唯一主观测，每个 Reader 5 个完整问题。20 对跨 Reader 的段落、排列、完整消息与提交 token ID 序列一致。两个 Reader 各 17,272 个输入 token，逐条与引擎计数一致，全部正常 `stop`。7B 和 14B 输出长度上限实测分别为 73 和 90，均无截断。原先两轮 24 个文件的 SHA-256 保持一致。
- 14B 的主命令耗时 40.51 秒，恢复命令耗时 10.42 秒，均退出 0。活跃请求耗时 29.617 秒，0.675 请求/秒、29.44 输出 token/秒，逐请求 P95 为 2.515 秒。同配置恢复及诊断前后 SQLite SHA-256 一致，确认未重跑主观测。2 次独立同输入诊断均与对应主观测的全文、答案、评分、输入输出 token 和结束原因相同。14B 诊断为 814/78 输入/输出 token，耗时 2.230 秒。
- 严格评分下，7B 全部 Acc/EM/F1 为 0.70/0.45/0.5702，14B 为 0.95/0.85/0.8690。原序 Acc 为 7B 4/5、14B 5/5，扰动序 Acc 为 7B 10/15、14B 14/15。两个 Reader 各翻转 1/5。以上均为五题 Smoke 结果。
- GPU 3 保护命令总耗时 161.08 秒，退出 0。NAS 005 中的 14B vLLM 0.6.1.post1 实测前缀缓存关闭，31 个合成分词 ID 与本机一致。14B PID `2843999` 和专用 18001 转发已退出。共享 7B 以原配置恢复为 PID `2844493`，健康检查、模型 ID、版本和本机分词对照通过。
- 原始输出、正式评分和诊断请求/响应位于 `tokenes_r/cache/g0/p2-smoke-prompt-005/`。独立验收、`compare-answer-parsers.py`、`answer-parser-diagnostic.json`、恢复与服务核验日志位于 `tokenes_r/cache/p2-prompt-005/`。宽松解析的 7 项本地用例通过，覆盖独立行、同行、非末行、重复、缺少和空标记。

### P2 会话结束时的 P3 交接设置

P2 已验收的配置为 `g0-en-v4-two-lines`、k=8、order 0 为原序，seed 42 另取三种不同排列。14B 保持 NAS 私有目录、BF16、TP=1、eager、32768 上下文及关闭前缀缓存。客户端并发 1、超时 90 秒、temperature 0、top_p 1、max_tokens 256、n=1。代码按现行严格协议评分，格式失败单列，四次均可评分的题才进入翻转分母。最终跨 run 评分协议待用户确认。

P3 预试使用原始 HotpotQA train 按 qid 排序以 seed 42 抽 200 题。按 P2 活跃请求速率粗估，800 次 7B 和 800 次 14B 请求分别约 13.2 和 19.7 分钟，另计检索、启动和恢复时间。

以下旧语料预试命令保留独立 run，需要先恢复隔离 ES 并核对 UUID，确认 GPU 3 的实际批量切换窗口。P2 的 15 分钟自动恢复窗口用于五题 smoke，P3 按实测耗时另行确认窗口。正式 G0 的 Wikipedia 20231101.en/Pyserini 后端须就绪才能提供正式运行命令，旧语料预试不用于正式 Go/No-Go。本次未执行以下命令。

```sh
p3_run=tokenes_r/cache/g0/p3-provisional-001
bash tokenes_r/cache/p2-prompt-005/observe.command.sh --sample-size 200 --output "$p3_run" --only-reader 7b
# 在获准的 P3 窗口切到同配置 14B 后
bash tokenes_r/cache/p2-prompt-005/observe.command.sh --sample-size 200 --output "$p3_run" --resume --only-reader 14b
```

### 2026-12-08 — P3 provisional 预试冻结

- 用户确认 P2 全部通过验收，批准旧索引上的 200 题预试，随后授权 7B 完成后切换 GPU 3。V4 Prompt 与 P2 实测解码、模型和部署保持原样。按 docs/protocol/P3_PROTOCOL.md 将正常结束但无法提取答案计为答错，API 和引擎故障独立补跑。
- 复用 `tokenes_r/cache/p2-es-001` 原私有数据和配置，启动 loopback 19220/19320，未复制索引。实测 `hotpotqa` UUID `-haaVa3LTPuOLKELkUdPgQ`、5,233,329 篇，健康检查及原索引身份通过。预检原始结果位于 `tokenes_r/cache/p3-provisional-001-audit/`。
- 运行目录为 `tokenes_r/cache/g0/p3-provisional-001/`。从仓库根执行 `bash tokenes_r/cache/p3-provisional-001-audit/observe.command.sh --only-reader 7b`。14B 在 7B 完成后用同配置与同目录恢复生成。

### 2026-12-08 — P3 检索及 7B 启动

- 评分与编排由 `f734f564e1d54dcb05c59cbbf9d0af3f40c6e595` 冻结，已推送并核对 `origin/main`。CPU 测试 12 项通过。200 题固定清单 SHA-256 为 `8d55fa8d36f83c4befbe85bc0c5c8ae8d44457195c7de8591572cd1c7d77313f`。
- 首次恢复 ES 的 daemon 在启动命令结束后退出，7B 首次启动在索引连接检查处退出 1，SQLite 无检索或生成尝试。保持隔离 ES 前台会话后复核 UUID、文档数、健康，随后执行 `bash tokenes_r/cache/p3-provisional-001-audit/observe.command.sh --resume --only-reader 7b`。200 道题各有一条有效检索，开始 7B 生成，调用端并发 1。
- 7B 开跑前 `/metrics` 验证前缀缓存关闭，模型、vLLM 版本和合成 tokenizer ID 比对通过。14B NAS 的 18 个权重及配置文件复核 SHA-256 全部通过，原 P2 NAS wrapper 哈希一致，无 GPU 的异常转储预检通过。暂未切换 GPU。

### 2026-12-08 — P3 7B 完成并切换 14B

- `7b-resumed-main.log` 记录主命令 783.20 秒、退出 0。7B 有 800/800 条可评分观测，200/200 道完整题，原序 98/200、扰动 275/600、翻转 38/200。格式、截断和基础设施失败均为 0。活跃请求 744.91 秒，输入 605,216、输出 37,144 token。7B 逐条审计退出 0，同配置恢复前后 SQLite SHA-256 一致。
- ES 主分片查询计数 1→201，与 200 条 SQLite 检索证据吻合。P3 的检索身份、排列算法与 seed、两端 Reader 配置、解码和 V4 Prompt 与 P2 逐项一致。
- 根据 7B 实测活跃请求的 744.91 秒，结合 P2 的 14B/7B 耗时比 1.5008 和 P2 14B 绝对速率，保守估计 14B 活跃请求 1,184.69 秒。加入 30% 速率波动与补跑余量和 300 秒启动及核验，向上取整到 5 分钟，设置 A800 自动恢复倒计时 2,100 秒。计算记录为 `window-plan.json`。
- 2026-12-08 16:05:32（UTC+8）启动保护窗口并暂停共享 7B。14B 在同一 GPU 3 的独立 NAS 运行目录启动，远端 8003 与本机专用 18001 均通过私有回环监听。通过健康、vLLM 版本、模型 ID、32768 上下文、关闭前缀缓存和 31 个合成分词 ID 的检查。

### 2026-12-08 — P3 provisional 完成

- 运行 ID `p3-provisional-001`，配置指纹 `b5120bb667453b834310f01f269a0ea0468e18d182d7d0702244784669a482fd`，运行代码 `f734f564e1d54dcb05c59cbbf9d0af3f40c6e595`。ES 主分片查询计数在 7B 后及 14B 后均为 201，基线为 1，等于本轮一次/题的 200 次检索。同题同序的 800 对跨 Reader 输入 messages 和 token ID 逐项一致。
- 14B 主命令 1,335.59 秒、保护命令 1,450.87 秒，均退出 0。实际 14B 活跃请求 1,314.90 秒。远端保护脚本在 16:28:30（UTC+8）触发正常收尾，释放 14B PID 2848640，原配置恢复 7B PID 2852911。共享 7B 健康、模型、前缀缓存关闭和 31 个分词 ID 均复核通过。专用 18001 转发关闭，ES 副本仍可查询。
- 两端各 800 次生成尝试、800 条可评分观测、200 道完整题，1,600 条输入计数均和引擎一致。7B 格式错误 0/800。14B 格式错误 1/800（0.125%），按冻结规则记错。两端 API/引擎失败、截断、缺失和补跑均为 0。完成态恢复命令均退出 0，SQLite SHA-256 不变。逐条审计和 SQLite 完整性检查退出 0。

| Reader | 总体 Acc / EM / F1 | 原序 Acc | 扰动 Acc | 逐题翻转（95% Wilson） | 输入 / 输出 token | 请求/秒 | 输出 token/秒 |
| --- | --- | --- | --- | --- | --- | ---: | ---: |
| 7B | 46.62% / 37.62% / 44.20% | 98/200（49.00%） | 275/600（45.83%） | 38/200（19.00%，14.17%–25.00%） | 605,216 / 37,144 | 1.074 | 49.86 |
| 14B | 51.00% / 38.75% / 45.24% | 104/200（52.00%） | 304/600（50.67%） | 33/200（16.50%，12.00%–22.27%） | 605,216 / 43,440 | 0.608 | 33.04 |

- 原序至扰动的错→对、对→错分别为 7B 22、41 条及 14B 23、31 条。合计 1,210,432 输入 token、80,584 输出 token。主请求 P95 分别为 1.288 和 2.560 秒。
- 本轮用 2017 HotpotQA 索引检验 20 道翻转数字条件。结果始终标为 provisional，正式 G0 仍待统一语料复核。
- 完整报告为 `tokenes_r/cache/g0/p3-provisional-001/report.md`，逐题翻转在 `tokenes_r/cache/g0/p3-provisional-001/per_question.jsonl`，逐观测与历史尝试在 `predictions.jsonl` 和 `run.sqlite3`。质量 bootstrap 区间和全部成本见 `audit.json`。固定清单、执行命令、ES 查询计数和服务恢复日志见 `tokenes_r/cache/p3-provisional-001-audit/`。
- 本机归档为 `tokenes_r/cache/p3-provisional-001-audit.tar.gz`，SHA-256 复核通过。自动审批因归档包含原始响应而拒绝额外复制到 NAS，完整原始数据与审计记录保存在本机归档和运行目录。
- 可直接复查：`PYTHONPATH=/tmp/tokenes-r-p1-deps.s6ohAo /media/data/conda/dengxin/vllm/bin/python -m tokenes_r.ops.audit_p3 tokenes_r/cache/g0/p3-provisional-001 --sample tokenes_r/cache/p3-provisional-001-audit/fixed-sample.json --p2-manifest tokenes_r/cache/p3-provisional-001-audit/p2-reference-manifest.json --output tokenes_r/cache/g0/p3-provisional-001/audit.json`。

### 2026-12-08 — FRAMES 自定义划分与 G0′

- 用户确认按 seed 42 抽 200 道 FRAMES-dev，剩余 624 道 FRAMES-test，测试内部另以 seed 42 冻结五折。Google 原始数据只有一个官方 `test`，仓库初查无 FRAMES 数据、处理代码或 `frames_gate0.py`。官方 `test.tsv` 固定 revision `58d9fb6330f3ab1316d1eca12e5e8ef23dcc22ef`，大小 484,887 字节，原始 SHA-256 `4255093c93b595b5b04c7c8dde290b48ec87d72ca0fb0b760d9dd02740d669ff`。原始首列稳定行 ID 为 0–823。标注字段和来源见 [FRAMES_RUNBOOK.md](../runbooks/FRAMES_RUNBOOK.md)。
- `python3 -m tokenes_r.frames_gate0 freeze --source tokenes_r/cache/frames-gate0-input-v1/test.tsv --manifest tokenes_r/frames_split_v1.json` 退出 0。其输出 SHA-256 `73f455c763bec09235bf574045b157ec4c61a3c0f154cc33d960ba99f55f47c9`。独立断言验证两个集合均无重复、交集 0、并集恰为全部 824 个 ID，测试折大小依次为 125、125、125、125、124。划分冻结后才计算分布和运行 G0′。
- 两组仅统计标注元数据。URL 紧凑列表有 8 道项目 test 题需拆分 44 个额外链接。展开、规范化并按同题文章去重，dev 有一个重复链接。固定 TSV 中 test 有 4 道题的标注数超过论文描述的 15 篇，最大 23。dev 有 1 个 Simple English Wikipedia 标注，test 各有 1 个短链接和搜索定位符，均按已发布标注保留。后续以同一固定清单评估。

| 组 | 题数 | 文章数均值 | 最小 | P05 | P25 | 中位数 | P75 | P95 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FRAMES-dev | 200 | 3.1900 | 2 | 2 | 2 | 3 | 4 | 6 | 10 |
| FRAMES-test | 624 | 3.2708 | 2 | 2 | 2 | 3 | 4 | 6 | 23 |

| 去重文章数 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 15 | 17 | 19 | 20 | 23 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FRAMES-dev | 74 | 72 | 27 | 11 | 8 | 4 | 2 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| FRAMES-test | 237 | 215 | 107 | 26 | 10 | 9 | 5 | 2 | 2 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

| 推理标签（多标签，计数） | FRAMES-dev（200） | FRAMES-test（624） |
| --- | ---: | ---: |
| Multiple constraints | 125 | 424 |
| Numerical reasoning | 76 | 217 |
| Tabular reasoning | 57 | 179 |
| Temporal reasoning | 69 | 209 |
| Post processing | 26 | 81 |

- G0′ 输入仅为 dev 的问题。MiniLM `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` 冻结 CPU 推理，最大 256 token、attention-mask 均值池化、L2 归一化。岭回归固定 `alpha=1`，每折只拟合另外 160 题，200 条折外预测每道仅一次。未调超参数。实测 Python 3.12.13、NumPy 2.3.5、SciPy 1.16.3、Torch 2.11.0+cu130（CPU 运行）、Transformers 5.12.0。
- **G0′ 未达初定门槛。** Spearman `0.2132037003`，95% 配对百分位 bootstrap `0.0786062145–0.3453951866`（seed 42，10,000 次有效重抽样）。点估计低于 0.3，区间也未整体高于 0.3。区间基于固定 OOF 预测重抽题，未计入重新拟合带来的变化。该诊断涉及标注文章数，正式检索所需 k 仍由 G1 和后续 gate 检验。
- `python -m tokenes_r.frames_gate0 distributions` 与 `diagnose` 均退出 0，完整参数见 [FRAMES_RUNBOOK.md](../runbooks/FRAMES_RUNBOOK.md)。第二次复核逐字节一致。运行脚本 SHA-256 为 `f77de0659baa9f3fe9c7acd8f41b6a4a8023b3bded58a1f704b4f760fb93e52f`。`tokenes_r/cache/frames-gate0-input-v1/distributions.json`（SHA-256 `b1ebbe47a73fb06b56294dea8f183e07adabc1b1721adbbaf454cf8e2af7516b`）保存边际与组合频数，`oof.json`（SHA-256 `60337efe2ab35287b3650c7139c18a8a969cfd7e95d70b2071c43f84914875dd`）保存逐题折号、标签和预测。test 数据仅用于获准的划分与聚合审计，任何当前测试折均不得用于该折训练或调参。E4 路由器完全留出 FRAMES。

### 2026-12-08 — G1 资源准备

- 核实 `wikimedia/wikipedia` revision `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`，`20231101.en/train` 41 片、6,407,814 篇、10.83 GiB。逐片长度与 LFS SHA-256 字段齐全，固定 revision 的 API 文件清单 SHA-256 为 `66b3a63005acf429f436dcf1c665ae8e9eea7257a4d464b7f9c0313b976b3ef1`。仓库、本机候选目录及 A800 用户 NAS 均未找到符合该快照的可复用语料或索引。PowerEdge 专用存储实查可用约 505 GiB，采用本地构建及运行。A800 NAS 目录配额及 I/O 待核实，本地 overlay 约 4.40 GiB。来源与环境版本见 [G1_RUNBOOK.md](../runbooks/G1_RUNBOOK.md)。
- 准备独立约 100 词分段、每片校验和与发布策略、分片索引检查及单一 Lucene 索引组装。估算约 3,000–4,200 万段、25–35 GiB JSONL、18–40 GiB `storeRaw` BM25 索引，建议给构建过程预留 160–200 GiB。用后续首个分片实测校准这些估算。
- 合成 smoke 在临时 Python 3.12.13、PyArrow 17.0.0、Pyjnius 1.6.1、JDK 21.0.13.1、Pyserini 1.2.0 下执行。`python -m tokenes_r.ops.wiki_passages` 处理两片含四篇文章的合成 Parquet，输出 3+1 段，保留末段与标题，空白文章不产段。复跑分段文件逐字节一致，错误源哈希与损坏输出均被拒绝。`python -m pyserini.index.lucene --storeRaw` 建两个分片、`WikiIndex.java merge` 合并 4 段、Lucene `CheckIndex` 验证通过。`LuceneSearcher` 对合成查询返回两个正确段落与原始标题、正文、ID；初次临时安装缺少声明依赖，随后补齐。当前 OpenAI SDK 对导入路径的凭据检查使用手册所列进程级回环占位配置解决。实测 Anserini jar SHA-256 `69270ba4d160826953347411ce5d7e205ce363766a9cc72ac9da3b945341af83`。建议的 Python 3.11 独立构建环境待正式构建时验收。
- 合成索引及完整性检查日志保存在 `tokenes_r/cache/g1-synthetic-20261208/`。两份 runbook 的 5 个 Bash 片段通过 `bash -n`，新 Python 脚本通过 `py_compile`。
- 验证 使用上轮 Python 环境及其测试依赖执行 `python -m unittest discover -s tokenes_r/tests -v`，退出 0，全部 12 项 G0 测试通过。`git diff --exit-code HEAD -- tokenes_r/adapters.py tokenes_r/data.py tokenes_r/evaluate.py tokenes_r/g0.py tokenes_r/storage.py tokenes_r/docs/protocol/P3_PROTOCOL.md` 退出 0。本轮只完成 G1 资源准备，正式 Wikipedia 分片下载、全量索引、G0 正式复核、G2 和全量实验未启动。

### 2026-12-09 — G1 正式语料与索引构建

- 用户确认沿正式方案的 G0′ 备选策略推进。保留结果、冻结划分、折外预测及初定门槛。此次 G1 构建限于自然快照、语料与索引完整性、top-64 工程验收。
- 在已确认的 PowerEdge 私有数据目录启动下载。固定 revision 的官方清单 SHA-256 与准备阶段一致。首片 64 KiB Range 请求返回 Parquet 文件头。
- G1 专用 venv 复用已验证的 Python 基础依赖，独立保留同版本 JDK 和 Pyserini 组件。Python 3.12.13、JDK 21.0.13.1、Pyserini 1.2.0、Anserini 1.1.1、PyArrow 17.0.0、Pyjnius 1.6.1。`pip check`、jar SHA-256 及合成索引的本地检索和 `doc.raw()` 检查均通过。
- 下载入口为 `bash tokenes_r/ops/wiki_download.sh "${G1_ROOT:?}"`。已有完整分片逐片复核长度及 SHA-256，未完成分片从 `.part` 接续。语料和运行日志保存在数据目录。

- 首片通过官方 SHA-256 校验。420,296,449 字节、156,289 篇文章、111,286,939 词，切出 1,190,322 段。切分 37 秒，JSONL 为 895,932,480 字节。单线程 Pyserini 建索引 92.81 秒，索引分片目录占用 657,543,168 字节。文档数核对及首片 Lucene `CheckIndex` 均通过，完整性检查耗时 12.52 秒。

- 官方 41 片共 11,630,929,031 字节，逐片通过长度及 SHA-256 校验。下载与校验从源清单落盘到结束约 66 分 47 秒，包含一次从单流切换到八路限速的断点恢复。下载完成态复核退出 0，用时 18.31 秒，复用全部 41 片。
- 共 6,407,814 篇文章和同数唯一文章 ID，空白文章 0。3,088,138,859 词切为 34,113,570 段，含 6,353,910 条不足 100 词的尾段，平均 90.53 词。JSONL 正文文件共 25,251,035,081 字节。切分与逐片校验累计 1,034 秒，41 个单线程分片索引的构建时间合计 2,673.97 秒，允许分片并行。

- 合并索引含 41 个 Lucene 段、34,113,570 条文档，删除数为 0。`CheckIndex` 退出 0，合并耗时 54.46 秒，完整性检查 123.49 秒。构建编排墙钟 4,407.46 秒（73 分 27 秒），包含等待下载分片、语料校验、切分、建索引、合并及 top-64 验收。最终文件校验清单 SHA-256 为 `2b678825a37332398cc762abe7a9b4b29e4ae312b2b63939228b5931a2fbe994`。
- Pyserini BM25 使用默认英文 analyzer 和 `k1=0.9, b=0.4`。一次合成预热后依冻结的 P3 HotpotQA train 顺序串行查询，200/200 题各返回 64 个唯一段落，合计 12,800 条，排名、分数及存储的 ID、标题和正文均通过核对。题目清单 SHA-256 为 `7cd3dca8b45493ff511bf63f8816f35588cdeff541ac1ecc928b55c479656ce0`。
- 索引完整性检查之后测得纯检索 P50/P95/P99 为 127.77/393.86/803.88 ms。含 64 条原文读取与校验的 P50/P95/P99 为 141.63/415.02/816.17 ms，吞吐 5.35 查询/秒，写盘耗时另于此测量区间。
- 构建完成态续跑 96.33 秒、退出 0，复核分片、最终索引文件及 top-64 输出哈希。已发布的语料清单、分片指纹、最终索引清单及检索记录前后 inode、字节数和修改时间一致。G0′ 划分、源 TSV、聚合分布和折外预测哈希复核通过，既有 G0 CPU 测试 12 项通过。整个 G1 构建使用专用目录、限速下载和低优先级 CPU/I/O。
- 产物在已确认的 PowerEdge `G1_ROOT` 下。语料统计为 `corpus.json`，合并索引为 `natural-v1/index`，性能与逐题记录为 `top64-v1/summary.json`、`top64-v1/retrieval.jsonl`。运行日志、执行脚本快照及哈希留存于同目录。复核入口见 [G1_RUNBOOK.md](../runbooks/G1_RUNBOOK.md)。
- 本轮完成 G1 工程验收。正式 G1 的证据召回与 Reader 质量曲线留待后续阶段。正式 G0、G2 和全量生成均未启动。

| 构建产物 | 实际占用字节 | GiB |
| --- | ---: | ---: |
| 原始 Parquet | 11,631,030,272 | 10.83 |
| 段落 JSONL、文章 ID 和清单 | 25,307,422,720 | 23.57 |
| 索引分片和分片日志 | 18,329,530,368 | 17.07 |
| 最终 Lucene 索引文件 | 18,328,555,520 | 17.07 |
| top-64 记录与基准 | 10,625,024 | 0.01 |
| G1 目录合计 | 74,680,508,416 | 69.55 |

### 2026-12-09 — G1 证据覆盖与召回诊断

- 在训练集固定抽样，NQ 与 TriviaQA 使用官方 DPR QA train，MuSiQue 使用 Answerable v1.0 train，HotpotQA 复用 P3 原始 train 200 题。FRAMES 使用已冻结 dev 200 题。`python -m tokenes_r.g1_samples` 退出 0，保存 1,000 个唯一问题键、答案和证据，并按独立暂存路径复算逐字节一致。只用冻结 dev 解析 FRAMES 问题与证据。来源、split、ID 和哈希见 [g1_samples_v1.json](../../g1_samples_v1.json)。
- `python -m tokenes_r.g1_retrieval` 在同一 `natural-v1/index` 上使用 Pyserini 1.2.0、Anserini 1.1.1、JDK 21.0.13.1、`k1=0.9, b=0.4`，退出 0，154.33 秒。200 条 HotpotQA 直接导入工程验收缓存，800 道新题各查询一次。合计 1,000 个 top-64、64,000 条命中、0 失败。复跑 `--resume` 新增 0 行，检索导出 SHA-256 `a3905b4b04a710251cc98b5d1455f57d085233ccbfcdc649f727980e030b0342` 一致。只读 `sha256sum -c index.sha256` 核对 534 项通过。自然索引保持已验收状态。
- `python -m tokenes_r.g1_coverage` 扫描原始 41 片、6,407,814 篇文章的 ID 和标题，最终运行退出 0，161.82 秒。FRAMES 直接覆盖 492/621，确认重定向或改名 4 篇，双重 URL 编码修复再确认 1 篇。最终 497/621（80.03%），每题标注出现次数覆盖 506/638（79.31%），全覆盖／部分／无覆盖为 105／93／2 题。124 处未匹配主要来自已验收 Parquet 输入缺页，含 3 个最早可见修订晚于快照的页面，另有 1 个 Simple English 链接和 1 个分类页。原因、补充方案和自然语料对照保留方式见 [G1_DIAGNOSTIC.md](../../results/g1/G1_DIAGNOSTIC.md)。
- `python -m tokenes_r.g1_recall` 退出 0。k=16→64 的证据召回分别上升 NQ 15.50、TriviaQA 5.50、HotpotQA 9.00、MuSiQue 7.63、FRAMES 9.40 个百分点。FRAMES 64 段答案字面命中 48/200，文章召回 202/638；未召回的 436 条标注中 132 次是快照缺失，304 次有文章但未进 top-64。所有疑似时效性及低召回样本保留。查看 `curves.csv`、`curves.png`、`per_question_coverage.jsonl` 和 `summary.json`。
- `python -m tokenes_r.ops.g1_reader_preflight` 使用 P3 当前本机 tokenizer 及模拟 transport，退出 0。两模型在 1,000 题 k=0 与 k=64 均未超过输入预算，最大输入分别为 177 和 14,487 tokens。V4、P3 解码和末行评分的缓存接入已核验。Qwen2.5-72B-Instruct 官方 BF16 权重清单 37 片／135.4 GiB，PowerEdge 与 A800 已查模型目录未找到可用副本，当前 A800 显存无法运行计划的 TP=4。100 条 FRAMES-dev 人工盲校准方案待生成后实施。真实 Reader、裁判及 G2 均未运行。
- 验证包含 `python -m unittest discover -s tokenes_r/tests -v` 16 项、`py_compile`、`bash -n` 与 `git diff --check`，均退出 0。另用原始训练数据核对 471 条 HotpotQA 句级证据，独立从缓存复算 8,000 个前缀，验证 64,000 条命中、题键及缓存复用。`independent-audit.log`、`offline-replay.log` 和 `artifacts.sha256` 留存于本轮目录。本次 Git 范围为 `tokenes_r/` 的诊断代码、固定 ID 清单和文档。
- 复查可直接执行 `cd tokenes_r/cache/g1-diagnostic-001 && sha256sum -c artifacts.sha256`。正式 G1 仍待决定语料方案并完成 FRAMES-dev 质量曲线。G0 正式复核和 G2 维持当前 gate 顺序。

### 2026-12-09 — TFDS Wikipedia 20230601.en 官方来源与续跑

- 用户确认正式统一语料为 FRAMES 原实验采用的 TFDS Wikipedia `20230601.en/1.0.0`。五组复用同一索引。主 Acc 和辅助 EM/F1 均基于标准答案。保留 FRAMES-dev 后续 100 条人工评分校准及 L3 独立改写。
- PowerEdge 实测 `gs://tfds-data/datasets/wikipedia/20230601.en/1.0.0/` 的匿名对象清单返回 200，首片固定 generation Range 返回 206。完整英文 `train` 含 256 个 TFRecord、6,672,479 条、21,454,952,088 字节。逐对象固定 generation、长度、MD5 和 CRC32C。已冻结的清单及元数据哈希见 [G1_RUNBOOK.md](../runbooks/G1_RUNBOOK.md)。
- 迁移前 PowerEdge 的 `/media/data` 为 XFS，实测可用 467,555,360,768 字节（约 436 GiB）。仓库所在 `/media/hnu` 同期可用约 84 GiB。根据用户最终指定，将新语料目录从 `tokenes_r/cache/` 迁到 `/media/data/hnu2021/dengxin/tokenes-r/wiki-tfds-20230601.en-v1/`，迁移前后核对 83 个文件的 SHA-256，通过后就地续传。旧语料、旧索引和历史实验目录留存。
- 启动 `python3 -m tokenes_r.ops.wiki_tfds_download "$G1_ROOT" --workers 12`，已验证中断后的 Range 回续。17:12 台北时间实测收到 2,388,490,708 字节（11.13%），24/256 片完成 MD5 校验，前 65.7 秒吞吐 2.57 MiB/s。17:24 实测 4,404,138,264 字节（20.53%），48/256 片完成；196 秒内平均 2.82 MiB/s。下载日志位于新语料目录。
- 下载在 171/256 片、14,841,771,665 字节时因连接中断退出，保留已验收和部分下载的文件。18:37 用独立分片重试及续传恢复。19:02 实测 19,253,813,260 字节（89.74%）、226/256 片校验完成，约 9 分钟平均 2.81 MiB/s。
- 复用旧 G1 100 词段落规则和同一 BM25 参数。首个完整官方 TFRecord 核对 GCS MD5、读取 25,963 条。合成 smoke 中旧 Parquet 与新 TFDS 入口除快照前缀外产物字节一致，验证尾段、空文、恢复、未过覆盖门槛时拒绝建索引、Lucene CheckIndex 及 Top-64 记录。日志目录 `/tmp/tokenes-r-tfds-smoke.zzfYaH`。既有 `python -m unittest discover -s tokenes_r/tests -v` 的 16 项测试全部通过。旧缓存直接标题复算为 492/621、按题出现次数 501/638；对照代码用相同输入验证 240 个变化值均为 0，并输出 PNG（`/tmp/tokenes-r-tfds-compare.u9NsDh`）。
- 19:14:33 台北时间，全部 256 个 TFRecord 及 3 个元数据对象通过官方长度和 MD5 校验，下载程序退出 0。全量本地 `source-sha256.txt` 的 SHA-256 为 `6f3eb5630a98bf093c1fef6f2e4f5e00a81aac0965193288fc42f3f402a04e2c`。下载后 `/media/data` 仍有约 416 GiB 可用。
- 19:14:59 完成 256 片和 6,672,479 篇正文的逐片哈希与标题扫描。FRAMES-dev 的唯一金标准定位符覆盖从 492/621（79.23%）增至 610/621（98.23%），提升 19.00 个百分点。逐题去重出现次数从 501/638 增至 627/638。全覆盖／部分／零覆盖为 189／11／0 题。新旧使用相同的直接标题规则。金标准定位符和快照内容保留原样。
- 90% 覆盖门槛通过后启动完整分段及索引。源码、运行命令和路径见 [G1_RUNBOOK.md](../runbooks/G1_RUNBOOK.md)。结果保存在 `tokenes_r/cache/g1-tfds-20230601.en-001/`，`coverage_gate.json` 的 SHA-256 为 `5784ce68a6ee5a537b945e96fcacfeaa145f4f942283f59e292d788601e9f4ab`。Reader、正式 G0、G2 及全量实验处于后续阶段。

- 构建首批 4 个分组后切换到 6 个低优先级进程，复用已索引分组。19:35:20 完成索引验收，恢复阶段耗时 954.19 秒、退出 0。共 6,672,479 篇、3,262,885,004 词、35,999,505 段，段落 JSONL 为 26,868,676,248 字节。单一索引包含 64 个 Lucene 段、0 删除。Lucene `CheckIndex` 用时 132.75 秒、退出 0；索引文件清单 SHA-256 为 `0ac61d605e0731aabb1b4df27663394a1b2295c719416c6653c4fb0598ef297d`。验收后 `/media/data` 约 354 GiB 可用。
- 19:39:55 完成 1,000 道题的 Top-64 及双语料诊断。SQLite 恰好 1,000 条尝试、每题一次，64,000 条命中均通过校验。`wiki_tfds_retrieval --resume` 退出 0，新增 0 条，同一检索导出 SHA-256 一致。新检索导出 SHA-256 为 `654a37979e93edf804e7b73ee52ddc2aa03e3f900f00b5ed9e9223e6b86c7185`。旧索引清单及旧检索导出原 SHA-256 核对通过。独立审计复算新、旧各 8,000 个前缀及各分母，并核对冻结题目文件、空白静态检查和 16 项单元测试。在本轮运行目录执行 `sha256sum -c artifacts.sha256` 可复核落盘产物。图表和对照见 [G1_TFDS_DIAGNOSTIC.md](../../results/g1/G1_TFDS_DIAGNOSTIC.md)。
- 新语料 k=16→64 的证据召回收益依次为 NQ +16.00、TriviaQA +4.00、HotpotQA +12.25、MuSiQue +6.54、FRAMES-dev +11.76 个百分点。FRAMES-dev 在 k=64 的文章召回为 227/638（35.58%），标准答案命中 53/200（26.5%）。MuSiQue k=64 的答案命中从 42.0% 降到 38.5%。保留全部固定题目。
- 正式 G1 还需 Reader 质量曲线。本轮结束于证据召回诊断，未启动 Reader 生成、正式 G0、G2 或全量实验。复跑命令和各产物路径见 [G1_RUNBOOK.md](../runbooks/G1_RUNBOOK.md)。

### 2026-12-09 — 冻结 TFDS 并启动正式 Reader 实验

- 用户接受五组 TFDS Top-64 召回，冻结 Wikipedia `20230601.en/1.0.0`，沿用原 BM25。两项实验独立记录在 `cache/g0/g0-formal-tfds-001` 和 `cache/g1/g1-reader-tfds-001`。均按缓存哈希和冻结题键导入，未发检索请求。
- 两轮 CPU 输入预检与现有 16 项单测退出 0。G0 每个 Reader 800 条，共 1,115,068 个输入 token，最大 1,775。G1 各 k 共 1,600 条，共 4,229,182 个输入 token，最大 13,786。全部为含 V4 chat template 的实际输入，另保留 256 个输出 token 预算。
- 共享 7B 上的正式 G0 烟测 3 题、12 条，命令退出 0。随后以同配置恢复运行，保留已经落盘的 12 个键。A800 GPU 3 停机前仍须检查共享服务和 GPU 进程。人工盲评待完成。

### 2026-12-10 — 正式 G0，7B 验收

`g0-formal-tfds-001` 的 7B 观察齐全，200 题 × 4 种顺序，800 个唯一键共 800 次实际请求。全部 800 条引擎输入计数与实际提交一致，800 条均有输出计数，1 条严格末行格式错误按约定计零分，0 截断、0 基础设施失败。同配置续跑新增 0 条，SQLite SHA-256 一致。离线从冻结 cache、完整输入和引擎原始响应复算通过。14B 为 0/800，故正式门槛结果为 **INCONCLUSIVE**。

| 7B 顺序 | 正确 / 分母 | Acc [95% CI] | EM [95% CI] | F1 [95% CI] | 旧语料 Acc / EM / F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全部 | 370/800 | 46.25% [39.88%, 53.25%] | 36.88% [30.88%, 43.50%] | 43.97% [38.07%, 50.31%] | 46.62% / 37.62% / 44.20% |
| 原序 | 91/200 | 45.50% [39.00%, 52.50%] | 35.00% [28.50%, 42.00%] | 41.82% [35.67%, 48.42%] | 49.00% / 41.50% / 46.93% |
| 扰动 | 279/600 | 46.50% [40.17%, 53.34%] | 37.50% [31.50%, 44.17%] | 44.69% [38.84%, 51.05%] | 45.83% / 36.33% / 43.29% |

- 以题为整簇，seed 42、2,000 次 bootstrap。全体 Acc、EM、F1 对旧语料的配对变化依次为 -0.38 [-5.75, +5.12]、-0.75 [-6.25, +4.75]、-0.23 [-5.23, +4.94] 个百分点。
- 翻转 **31/200（15.50%，Wilson 95% CI 11.14%–21.16%）**，旧语料为 38/200（19.00%，14.17%–25.00%），配对变化 -3.50 [-10.00, +3.00] 个百分点。原序错→扰动对 28 条，原序对→扰动错 22 条。
- 实际输入 1,115,068 token（均值 1,393.84，旧 605,216 / 756.52），输出 38,901 token（均值 48.63，旧 37,144 / 46.43）。请求活跃 781.52 秒，1.024 请求/秒、49.78 输出 token/秒，旧值 744.91 秒、1.074 请求/秒、49.86 输出 token/秒。本轮延迟均值/P50/P95 为 0.977/0.925/1.408 秒，旧为 0.931/0.887/1.288 秒。788 条主续跑命令 wall time 788.54 秒，另有同配置烟测 12 条。
- 正式汇总、逐题四次 Acc、原始生成和审计文件均位于 `tokenes_r/cache/g0/g0-formal-tfds-001/`。旧 14B 的 33/200（16.5%）保留于 `p3-provisional-001`，正式 14B 按本轮数据判定。

### 2026-12-10 — G1 Reader，输入与人工校准状态

- `g1-reader-tfds-001` 通过 CSV/SQLite 导出和缓存身份的离线复核。八档每档已准备 200 个键，目前实测 0/1,600，质量、配对区间和曲线判定待 14B 完成。CPU 预分词的实际输入均值按 k=0/1/2/4/8/16/32/64 为 97.95/254.29/415.61/733.56/1,374.76/2,660.06/5,232.10/10,377.61，合计 4,229,182 token。
- G1 八档临时模拟传输验证 2 题 × 8 档，完整请求/响应审计通过，恢复新增 0 条。合成烟测在临时目录，与正式数据独立。独立绘图入口通过合成数据 PNG 输出核查。19 项单测通过。
- 人工评分待完成。正式 G1 齐全后按 seed 42 生成 100 条冻结清单与盲表，至今无人工标注。G2 和全量实验未启动。

### 2026-12-10 — A800 14B 窗口核查

- NAS 14B 权重 18/18 文件哈希与 P3 校验清单相符。P3 14B 请求模型结合本轮 5,344,250 个输入 token 的长度分布，估计活跃时长 4,375 秒，35% 余量及 600 秒启停/恢复预算后向上取整得 6,600 秒。正式试跑会按实际长度分层复估。
- GPU 3 的共享 7B 持续在线。独立 NVML PID `3416668` 在四卡的占用为 5,713 / 8,593 / 11,564 / 2,143 MiB。该 PID 在当前容器的普通权限及 root 进程表均不可见。容器内 root `llama-server` PID `2941704` 加载 Qwen3-14B-Q8_0，持有四卡设备句柄，监听 8000 且健康。服务 `/props` 报告 vision、video、audio 均为 false，启动参数没有视觉投影选项。现有证据尚无法直接映射宿主 PID。GPU 3 切换和旧服务恢复需满足既有卡释放及窗口条件。
- 使用 [正式 Reader 操作清单](../runbooks/FORMAL_READER_RUNBOOK.md) 内的保护入口续跑。当前共享服务未停机，14B 未启动。本轮两项 SQLite 和所有历史运行目录保留。

### 2026-12-10 — 用户授权共享 7B 与专用 14B 切换

- 用户批准在 GPU 3 停共享 7B、使用原 14B 配置并恢复 7B。额外四卡任务归他人所有，始终保留。新运维目录为 `tokenes_r/cache/formal-reader-tfds-shared-001-ops/`，科学运行 ID 和 SQLite 继续复用。
- 停机前复核共享 7B 空队列、进程与双端口身份。A800 保护会话只对已验证的共享 7B 和专用 14B 发停止信号。14B 在 GPU 3 只保留已观察的额外进程且空闲至少 74,000 MiB 时启动；监测外部占用及显存余量，必要时提前退回 7B。恢复先等专用进程退场和足够空闲显存，再按原参数启动 7B，复查服务健康、引擎、缓存与分词。
- 保持 P3 的部署和禁用前缀缓存。按先前实际输入与吞吐估算 110 分钟，保护计时设 7,200 秒留余量，完成即恢复。先提交同一主键下 20 条 G0 和 40 条 G1 试跑，根据长短输入实测复估，再串行完成两个正式批次。

- A800 守护在 00:16:52（UTC+8）停止已核查的共享 7B，00:16:56 启动专用 14B。健康、vLLM 版本、模型、分词和禁用前缀缓存通过核查。第三方进程持续占用 2,143 MiB；试跑后额外用途的 NVML 15 秒采样没有返回其活动样本。专用 14B 实测占用 47,965 MiB，整卡尚余 31,138 MiB。
- 正式键内的两次试跑退出 0，G0 20/20，G1 40/40。G0 单次请求平均 2.383 秒；G1 八档按 k 顺序为 1.483/1.626/1.692/1.983/1.948/2.467/2.617/3.779 秒。根据试跑修订剩余活跃请求约 88.4 分钟。主批次复用试跑键。

### 2026-12-10 — 正式 G0，14B 验收及门槛

两个 Reader 各 800 条、各 200 道完整题均通过独立复核。14B 800 条均正常结束、可评分及核对引擎 token，无补跑。14B 有 **27/200 道翻转（13.50%，Wilson 95% CI 9.45%–18.93%）**，按冻结的点估计门槛，正式 **G0 PASS**。

| 14B 顺序 | 正确 / 分母 | Acc [95% CI] | EM [95% CI] | F1 [95% CI] | 旧语料 Acc / EM / F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全部 | 401/800 | 50.12% [44.00%, 56.88%] | 39.25% [33.12%, 45.87%] | 47.06% [40.95%, 53.36%] | 51.00% / 38.75% / 45.24% |
| 原序 | 102/200 | 51.00% [44.50%, 58.50%] | 39.50% [32.99%, 46.50%] | 47.59% [41.12%, 54.20%] | 52.00% / 40.00% / 46.30% |
| 扰动 | 299/600 | 49.83% [43.67%, 56.67%] | 39.17% [33.00%, 45.83%] | 46.88% [40.83%, 53.30%] | 50.67% / 38.33% / 44.89% |

- 以题为整簇配对旧语料 14B，全体 Acc、EM、F1 变化为 -0.88 [-6.00, +4.50]、+0.50 [-4.62, +5.75]、+1.81 [-3.04, +7.00] 个百分点。旧翻转为 33/200（16.50%），配对变化 -3.00 [-8.50, +2.50] 个百分点。原序错→扰动对 17 条，原序对→扰动错 24 条。
- 14B 实际输入 1,115,068 token（均值 1,393.84，旧 605,216 / 756.52），输出 42,384 token（均值 52.98，旧 43,440 / 54.30）。请求活跃 1,475.39 秒，0.542 请求/秒、28.73 输出 token/秒，旧值 1,314.90 秒、0.608 请求/秒、33.04 输出 token/秒。较长实际输入计入端到端统计。引擎采样的解码速率约 43.5 token/秒，与按 P3 请求耗时拟合的约 43.5 token/秒相近。
- 14B 请求延迟均值/P50/P95 为 1.844/1.702/3.014 秒，旧值 1.644/1.548/2.560 秒。两套 Reader 的逐题翻转、配对区间与开销见 `tokenes_r/cache/g0/g0-formal-tfds-001/summary.json`。G1 14B 主批次已接续。

### 2026-12-10 — G1 FRAMES-dev Reader 质量与人工校准

**G1 PASS。** TFDS 文章覆盖 610/621（98.23%）。五组从 k=16 增至 k=64 的证据召回均上升，其中 FRAMES 的文章标注微召回从 23.82% 增至 35.58%。质量曲线非平坦，题内预算交换置换检验 p=0.0010（10,000 次）。闭卷 k=0 的 Acc、EM、F1 点估计均最高。检索档 Acc 在 k=1 下探至 6.0%，增长到 k=32 的 11.5%，k=64 为 11.0%。

| k | 正确 / 200 | Acc [95% CI] | EM | F1 | 平均实际输入 token | 平均输出 token | 活跃输出 token/秒 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 28 | 14.00% [9.50–18.50%] | 9.50% | 20.40% | 97.94 | 60.10 | 37.18 |
| 1 | 12 | 6.00% [3.00–9.50%] | 4.00% | 9.12% | 254.28 | 56.88 | 36.05 |
| 2 | 13 | 6.50% [3.50–10.00%] | 4.50% | 10.95% | 415.61 | 61.81 | 35.93 |
| 4 | 17 | 8.50% [5.00–12.50%] | 5.00% | 11.82% | 733.55 | 64.60 | 35.03 |
| 8 | 14 | 7.00% [3.50–10.50%] | 4.50% | 13.77% | 1,374.76 | 69.20 | 34.04 |
| 16 | 20 | 10.00% [6.50–14.00%] | 8.00% | 17.64% | 2,660.06 | 74.08 | 30.83 |
| 32 | 23 | 11.50% [7.50–16.00%] | 6.00% | 16.54% | 5,232.10 | 82.25 | 27.40 |
| 64 | 22 | 11.00% [7.00–15.50%] | 5.50% | 18.57% | 10,377.60 | 92.28 | 21.96 |

八档共用逐题 bootstrap 样本，seed 42、1,000 次，以下为 Acc 差值及配对 95% 区间。

| 比较 | Acc 变化百分点 [95% CI] |
| --- | ---: |
| k=0→1 | -8.00 [-13.00, -3.00] |
| k=0→2 | -7.50 [-12.50, -2.00] |
| k=0→4 | -5.50 [-11.50, +0.00] |
| k=0→8 | -7.00 [-12.50, -1.50] |
| k=0→16 | -4.00 [-9.50, +1.01] |
| k=0→32 | -2.50 [-7.50, +3.00] |
| k=0→64 | -3.00 [-7.50, +1.51] |
| k=16→64 | +1.00 [-3.50, +5.50] |
| k=32→64 | -0.50 [-5.00, +4.00] |

- k=16→64 的平均输入增加 7,717.55 token，其 Acc 增益区间跨零。k=64 比闭卷多 10,279.66 token/题，Acc 低 3.0 个百分点。逐档 Acc、EM、F1、实际输入成本及全部 28 对预算的配对区间保存在 summary.json。
- 八档各 200 条、共 1,600 个唯一键与实际请求。引擎输入数全部匹配，1 条格式错误及 4 条输出到限按冻结规则计零分，基础设施失败及补跑均为 0。总实际输入 4,229,182 token、输出 112,242 token，请求活跃 3,679.54 秒，端到端 30.50 输出 token/秒。定时引擎采样覆盖 G1 约第 47–1597 条期间，解码 43.07 token/秒。
- 逐题原序生成在 `tokenes_r/cache/g1/g1-reader-tfds-001/predictions.jsonl`，含输入、顺序、输出、评分、token 和状态，供同配置的后续 G2 按键连接。同目录另存 quality_cost.csv、quality_cost.png、SQLite 和 SHA-256 清单。
- seed 42 的 100 条盲评样本已冻结，100 个互异 qid，每档 12 或 13 条，各档均有自动对与自动错样本。自动对/错为 42/58。统一题型空白后，覆盖多约束 56、数值 44、表格 43、时序 42、后处理 22 条，多标签可重叠。盲表只含 ID、问题、标准答案、提取答案。两位评分员和第三人裁决表保留空值，人工评分明确待完成。

### 2026-12-10 — 共享服务恢复和交付验证

- 同一 14B 会话完成正式 G0 800 条与 G1 1,600 条。00:16:52（UTC+8）开始切换，01:44:58 触发结束恢复；01:45:55 完成本地 18000 核验，远端 8002 恢复原 Qwen2.5-7B，模型版本、分词及关闭前缀缓存相符。本次 14B 已退出，专用转发 18001 已关闭。
- 两轮生成均通过冻结缓存、SQLite 完整性、精确输入 token 与原始响应重算；G1 校准盲表、PNG 和文件哈希通过核验。G2 和全量实验未启动。

- 最终验证：`python -m unittest discover -s tokenes_r/tests -v` 在已验收 CPU 环境退出 0（19 项）。`sha256sum -c tokenes_r/cache/g1/g1-reader-tfds-001/artifacts.sha256` 和 `git diff --check -- tokenes_r` 均退出 0。独立比较 P3 与正式 G0 的 800 个排序槽位及 G1 的 1,600 个原序唯一键，均通过。实际保护日志、服务核验、速率采样和单测输出位于忽略目录 `tokenes_r/cache/formal-reader-tfds-shared-001-ops/20261209T161627Z/`。

### 2026-12-10 — FRAMES-dev Pipeline 与评分审计

- [Markdown 审计报告](../../results/frames/FRAMES_DEV_PIPELINE_AUDIT.md)收录冻结 dev 中 30 道固定随机样本、k=0/8/64 的 90 条完整缓存输出及两档金标准文章首命中。200 道题的 TSV 问题和答案逐字一致，答案长度中位数 2 词，完整句子 32/200，数值答案 87/200。
- 本机 CPU 离线对比原始 TSV、运行 manifest、已缓存请求与响应、固定 TFDS 召回及质量 CSV。1,600 个唯一键的输入前缀、答案提取和 Acc/EM/F1 均吻合，1 条格式错误、4 条输出到限按冻结规则计零分。抽样发现数值等价、全名和释义被字面 Acc 漏判，以及错误答案因包含 gold 字串被判对。语义偏差的净方向有待人工盲评。
- 本轮使用已有缓存完成审计，未调用 GPU 或 LLM，也未启动新实验。

### 2026-12-10 — V4/V5 Reader Prompt 对照

- 用户批准在五个冻结样本池各抽 20 题，以原 14B 在 k=0/8/64 比较 V4 与 V5。原序、TFDS 缓存、冻结解码与评分沿用。6,200 次原序扩跑和 G2 延后。
- 用户明确持续授权 A800 GPU 3 上共享 7B 与本项目专用 14B 的切换。每轮执行既有空队列、进程身份、第三方进程保留、自动恢复与服务验收要求。此次窗口上限 40 分钟。

- CPU 预检冻结 100 题及 600 个键，独立核验复用 80 条历史 V4（FRAMES 60、HotpotQA k=8 原序 20）。需新生成 220 条 V4 与 300 条 V5。准备产物位于 `tokenes_r/cache/reader-prompt-v4-v5-001/`。
- 使用 [Prompt 对照操作清单](../../results/prompt_comparison/PROMPT_COMPARISON.md) 的专用入口。为 40 分钟窗口预留恢复时间，本次 A800 自动恢复触发点设为 2,050 秒。

- CPU 预检、19 项既有单测和 V5 模拟传输核验通过。14B 首批 26 条于同一批正式键上完成，试跑命令 95.54 秒、退出 0。25 条正常结束、1 条输出到限，均可评分。主批次接续其余 494 条。

- 主批次补齐 494 条，命令 1,452.63 秒、退出 0。总计 520 次新请求、520 个唯一键，其中 514 条正常可提取、6 条 V5 截断，基础设施失败和重试均为零。合并 80 条匹配的历史 V4 为 600 条，含 1 条历史 V4 格式错误。请求实际活跃约 1,514.85 秒。
- 审计从 SQLite 及原始响应重算 600 个键、逐条输入 token、引擎用量与评分。完成态再次执行 `--generate` 后 SQLite SHA-256 一致。历史 G1 文件清单全部通过哈希校验。120 条 FRAMES 原始预测、盲评表和映射均齐备。
- 五组结果见 [Prompt 对照报告](../../results/prompt_comparison/PROMPT_COMPARISON.md#实测结果)。FRAMES k=0/8/64 的 Acc 分别为 15%→35%、5%→15%、5%→5%。k=8 的字面拒答为 4/20→10/20，k=64 的截断为 0/20→5/20。V5 仍为候选。6,200 次原序扩跑和 G2 均未启动。
- 03:18:29（UTC+8）停共享 7B，03:44:59 开始恢复，保护命令全程 1,669.00 秒、退出 0。原 7B 在 8002 恢复，本机 18000 的健康、模型、vLLM 版本、禁用前缀缓存及分词通过验收。14B 退出、专用 18001 转发关闭。第三方进程继续在卡 3 占用 2,143 MiB。运维日志位于 `gpu-20261209T191808Z/`。

### 2026-12-10 — V6 Reader Prompt 配对对照

- 用户批准在上一轮冻结的 100 题上追加 V6，复用原序 k=0/8/64 的 600 条 V4/V5 观测。本轮仅有 300 个新生成键，沿用原 Reader、TFDS Top-64、解码与评分，继续保留正式 V4。此次运行独立写入 `tokenes_r/cache/reader-prompt-v6-001/`。
- 上一轮产物清单的 10 个哈希通过校验。现有 CPU 测试 19 项全部通过。GPU 3 上共享 7B 的运行、等待和换出队列均为零，第三方 NVML PID `3416668` 占用 2,143 MiB。使用同一受保护入口和原服务恢复流程，A800 自动恢复计时设为 1,500 秒。先跑同一批冻结键中的 15 条，正常结束后按键续跑其余 285 条。
- CPU 准备命令为 `python -m tokenes_r.ops.prompt_compare_v6 --baseline tokenes_r/cache/reader-prompt-v4-v5-001 --output tokenes_r/cache/reader-prompt-v6-001 --prepare`。GPU 入口为 `bash tokenes_r/ops/prompt_compare_gpu.sh tokenes_r/cache/reader-prompt-v6-001 1500 3416668 tokenes_r/cache/reader-prompt-v4-v5-001`。

- CPU 准备退出 0，读取上一轮逐题清单与缓存，复核 600 条 V4/V5，冻结 300 个 V6 键。V6 三档输入预检合计 1,170,521 token，最长 15,748 token，均有足够的 256 token 输出余量。模拟传输核对候选系统文本、原用户文本、解码和最终答案评分，通过。
- `gpu-20261210T073859Z/pilot-1.log` 记录 15/15 条正常可提取，全部通过输入用量核对，命令用时 54.10 秒、退出 0。k=0/8/64 的试跑请求平均耗时为 2.44/1.97/4.12 秒。主批次已接续剩余 285 条。

- 主批次 285/285 条，命令用时 705.62 秒、退出 0。V6 合计 300 条正常停止并通过答案提取和用量核对，生成失败、重试、截断均为 0。请求耗时合计 726.41 秒。复用 600 条 V4/V5 后，900/900 条观测齐备。
- 15:39:23（UTC+8）停止已核验的 7B，15:52:50 触发恢复。保护命令全程 894.83 秒、退出 0。原 7B 在远端 8002 恢复，本机 18000 接口的健康、模型、vLLM 版本、禁用前缀缓存和分词均通过验收。远端 8003 和本机专用 18001 均已关闭。第三方 PID `3416668` 保留，占用仍为 2,143 MiB。运维日志位于 `gpu-20261210T073859Z/`。
- 三版总体 Acc 为 28.3% / 33.3% / 34.0%，V5→V6 配对差值 +0.7 个百分点（95% CI -3.3 至 +4.7），EM 为 15.3% / 24.7% / 17.0%，F1 为 27.1% / 37.1% / 31.1%。V5→V6 平均输出由 113.5 降至 55.6 token。FRAMES k=64 的 5/20 条 V5 截断全部恢复为正常停止。六个原截断键的 V6 均判错。
- FRAMES k=8 字面拒答由 V5 的 10/20 降至 V6 的 6/20，四个从拒答转为非拒答的键均判错。两档检索合并后的字面拒答为 37/194→38/200，共同可提取的 194 条上为 37→38。分数据集和三档指标见 [Prompt 对照报告](../../results/prompt_comparison/PROMPT_COMPARISON.md#三版本实测结果)。
- CPU 报告命令退出 0，SQLite 完整性、900 条输入与正式评分、三版本的逐题对应、分母、token 与延迟分位数通过复算。上一轮产物清单和 V6 manifest 固定的父运行文件均通过复核。 完成态再次执行 `--generate` 退出 0，SQLite SHA-256 一致。正式 Prompt 仍为 V4。G2、全量生成和 6,200 次扩跑均未启动。

### 2026-12-10 — V6 正式冻结与原序基线准备

- 用户审阅后采用 `reader-en-v6`，结束 Prompt 迭代。正式运行 ID 为 `formal-v6-original-001`，输入为已冻结的 1,000 题和 TFDS Top-64，八档均使用 BM25 原序前缀。配置包含 V6 正文、解码、部署、tokenizer、样本、语料/索引、检索缓存及 300 条来源 V6 观测的指纹。V4、V5 与小样本 V6 对照继续由原入口复核。
- 先用 CPU 复核 300 条已有 V6 的完整输入、响应和字符串评分，计算 8,000 个输入的 token 和上下文余量。生成请求保持 `max_tokens=256`。FRAMES 继续采用同一字符串评分并保存完整生成文本。
- A800 只读核查发现共享 7B 在远端 8002 监听，本机 18000 健康。GPU 3 上第三方 NVML PID `3416668` 占用 2,143 MiB。启停仍由远端自动恢复保护程序执行，切换前再次核查身份、空队列、显存与共享服务。正式批次前比较两轮串行与并发 2、4 的 40 个配对输入，逐条完整输出一致且快于串行的并发才可进入主批次。诊断请求独立保存。
- `--prepare` 退出 0，`PRAGMA integrity_check` 返回 `ok`，已导入 300 个 V6 唯一键。配置指纹 `a7f6ddf0d660c17e2bb1a67d5133528df0ca0864f42223890c85b5fab8fd89e7`。8,000 个输入合计 21,051,475 token，最长 15,748。剩余 19,880,954 输入 token，按历史 V6 输入长度回归估计串行活跃时长 16,295 秒。包含约 35% 浮动及启停/验证余量，A800 自动恢复倒计时设为 23,100 秒。运行结束、14B 故障或第三方显存条件改变时触发提前恢复。

```bash
bash tokenes_r/ops/prompt_compare_gpu.sh tokenes_r/cache/formal-v6-original-001 23100 3416668 --formal-v6
```

- 首次窗口内，首轮 40 次串行诊断请求完成后，汇总因缺少诊断来源字段退出 1，未启动主批次。16:28:44（UTC+8）开始恢复，远端 8002 及本机 18000 的共享 7B 通过健康、模型、引擎、缓存和分词核验，专用 18001 已关闭。保留 `formal-v6-original-001` 的预检与运维日志。
- 修正诊断来源字段，在 CPU 合成数据上验证四轮诊断和并发决定的复算。23 项单测通过，绘图烟测输出 2268 × 1242 PNG，14 个历史 V6 产物哈希全部匹配。生成源码指纹变化后以 `formal-v6-original-002` 重新预检。
- `formal-v6-original-002` 预检退出 0，核验并导入同一批 300 条 V6，配置指纹为 `3936208dab8d785b4618e4e1bb9cc1430883a9332131bb115e2bcf1d2d624d83`。16:31 启动第二个受保护窗口，本机 `tmux` 会话为 `tokenes-r-formal-v6-original-002`。成功恢复后会自动检查完成态续跑是否改变 SQLite 并运行 CPU 审计和绘图。24 项 CPU 单测已通过，包括从模拟传输到完整逐观测报告。
- 并发诊断 `--probe` 退出 0。两轮串行各 40 条，耗时 85.46 和 82.94 秒，全文、最终答案、评分、结束原因和 token 数逐条一致。并发 2 耗时 50.61 秒，11 条全文、9 条最终答案、1 条 Acc 不同；并发 4 耗时 35.52 秒，13 条全文、9 条最终答案不同。相对较快的串行轮，两档加速为 1.64 倍与 2.34 倍。四轮基础设施失败均为 0。正式批次使用并发 1，16:38 确认日志显示 `7700 pending (workers=1)`。这 160 次诊断请求独立存放，不计入 8,000 条主观测。
- 用户要求任务结束后 GPU 3 上保留 Reader 服务。实验结束照既有协议切回共享 7B，复核服务与 GPU 占用后保持其运行。

```bash
tail -n 15 tokenes_r/cache/formal-v6-original-002/gpu-*/*-1.log
cat tokenes_r/cache/formal-v6-original-002/execution.*/execute.log
```

### 2026-12-11 — V6 原序基线验收

- 主生成于 2026-12-10 21:01（UTC+8）结束，退出 0。8,000 条唯一观测含 300 条历史 V6 和 7,700 条新生成，新批次未重试。终态为 7,994 条可提取正常答案、3 条格式错误、3 条截断，后两类按协议计零分。新增请求活跃 261.80 分钟，吞吐 0.490 请求/秒。
- GPU 保护于 21:01:31 停止专用 14B，发现远端 8002 已被更早启动的 GPU 0 7B 占用，GPU 3 恢复返回 `recovery_failed`。自动报告因此中止。12 月 11 日复核远端 8002 和本机 18000 的 7B 已在线，健康、vLLM 0.6.1.post1、分词和关闭前缀缓存均通过。远端 8003 和本机专用 18001 已关闭，GPU 3 只有原有第三方进程，占用 2,143 MiB。保留原恢复日志和现有服务。复核证据见 `formal-v6-original-002/reconcile.zhh91OpE/`。
- 从 SQLite 补做 CPU 审计，8,000 条及 48 个汇总格的分母通过核对。完成态执行 `--generate` 跳过全部键，数据库 SHA-256 不变。24 项单测、Shell 语法和差异检查通过。逐条原始输出保存在忽略目录 `formal-v6-original-002/predictions.jsonl`，其中 1,600 条 FRAMES-dev 预测可在 Judge 协议确定后重评分。[八档结果与曲线](../../results/v6_original/V6_ORIGINAL_RESULTS.md)。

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
### 2026-12-11 — V6 G0 复核及 G2 扰动预检

- 用户接受现有统一 Reader，授权按正式规则执行 V6 14B G0，达标后自动接续 G2 扰动生成。V6 配置指纹保持 `3936208dab8d785b4618e4e1bb9cc1430883a9332131bb115e2bcf1d2d624d83`。八档计划计数为 1、1、2、8、8、8、8、8 条/题。每个 HotpotQA k=8 题的前三个扰动均与历史正式 G0 的排列核对，同一新观测同时供 G0 和 G2 A 组使用。
- A800 远端 8002 的共享 7B 由 `luoyichen` 账号在 GPU 0 上运行，tmux pane PID `3156646`。核查时运行、等待及换出队列均为零。日志中最近一次成功生成是 12 月 10 日 20:42（UTC+8）。12 月 11 日 01:39 的请求是上一轮项目服务分词核验。日志的生成调用来自回环地址，无法确认个人来源。GPU 3 只有第三方 NVML PID `3416668`（2,143 MiB），可用显存 79,103 MiB。8003、本机 18001 空闲，保留现有 7B。
- CPU 准备在 `tokenes-r-v6-g0-g2-cpu` tmux 运行，日志位于 `tokenes_r/cache/formal-v6-g0-g2-001-logs.N41ZZP/prepare.log`。首次命令因 tmux 环境没有传入原有 ujson 路径退出 1。第二次在 pane 命令中声明既有依赖路径，耗时 553.14 秒、退出 0。逐条导入 8,000 条已核验原序，并生成 44,000 条唯一输入计划。运行目录 `tokenes_r/cache/formal-v6-g0-g2-001`，实验清单指纹 `7278bcd949b9313a4c62dd3031895f601c6650ef321c5071155727d9c29fc776`。已有及新增共 27 项 CPU 测试通过。GPU 启动与断点入口见 [正式 Reader 操作清单](../runbooks/FORMAL_READER_RUNBOOK.md#v6-正式-g0-复核与-g2-扰动生成)。
- 用户授权在卡 0 服务空闲时关闭。两次核验运行、等待和换出队列均为零，无活动连接，生成成功计数稳定为 5,040。02:08:46（UTC+8）仅向已核验的 PID `3156646` 发 TERM，02:09:32 原设置的共享 7B 在卡 3 的 8002 健康，pane PID `3200499`。卡 3 上第三方进程仍保留 2,143 MiB。运维记录见 `formal-v6-g0-g2-001-logs.N41ZZP/gpu0-idle-move.log`。
- 600 条 G0 新输入为 852,501 token，预计活跃请求 17.30 分钟。若通过，余下 35,400 条为 141,288,772 token，估计 23.03 小时。估计使用实际 V6 chat token 和 7,700 条同数据集、同 k 的 V6 串行请求延迟。根据约 23.32 小时活跃请求估计设 26 小时固定总窗口，含 450 秒服务恢复预留，不滚动延长。到期先结束请求并保留断点。
- GPU 批次由本机 tmux `tokenes-r-v6-g0-g2-001` 和 A800 tmux `tokenes-r-prompt-gpu3-20261210T181117Z` 保护。窗口从 12 月 11 日 02:11:36 至 12 月 12 日 04:11:36（UTC+8），本机将 04:04:06 设为最迟交接恢复的时间，开始请求前另查剩余时间。保护进程通过核验后切出卡 3 的共享 7B。逐条预测保存至运行 SQLite，日志位于 `gpu-20261210T181117Z/`。GPU 退出后 tmux 自动独立运行 CPU 审计并记录退出状态。
- 02:19:16（UTC+8）结束会话前以只读 SQLite 核实。15 条串行试跑已纳入正式键，新增 G0 239/600 条均为正常状态，合计 439/800 条已评分。实测请求均值 1.653 秒，预计 02:29 完成 G0。若通过，预计 12 月 12 日 01:30 左右完成 G2 生成。会话结束后原 tmux 继续运行。可用 `tail -f tokenes_r/cache/formal-v6-g0-g2-001/gpu-20261210T181117Z/generate-1.log` 查看进度，并以 `g0_summary.json` 核实门槛。运行结束后核对 `gpu-window.exit.status`、`report.exit.status` 与运维目录下的 `7b-restore.status`。
- 02:29:38（UTC+8）V6 G0 PASS，800/800 条有效，200/200 题完整，21 道翻转（10.5%，Wilson 95% 区间 6.97%–15.52%）。随后自动开启 G2。19:24:43 状态检查的 SQLite 全库统计查询持有读锁，19:24:49 生成进程因下一条写入超时报错退出。已提交 28,307 条 G2 新扰动，含 3 条格式错误和 14 条截断，累计 36,907 条。其余 7,093 条均为 FRAMES-dev，实际计划输入剩余 28,377,758 token，依据该数据集 V6 串行延迟估计活跃生成约 5 小时 35 分钟。
- A800 自动恢复程序验证并停止本次专用 14B，GPU 3 的共享 7B 在 8002 恢复（PID `3429201`），本机 18000 的健康、模型、引擎、前缀缓存及分词复核通过，18001 专用转发退出。第三方 PID `3416668` 保留。中断日志和恢复证据见 `gpu-20261210T181117Z/`。本机会话 `tokenes-r-v6-g0-g2-resume-001` 等待原会话 CPU 审计结束，成功后按相同指纹和 SQLite 唯一键自动补齐。新保护窗口按原截止时间扣除 15 分钟额外余量计算，无延长。续跑日志位于 `formal-v6-g0-g2-001-resume.jXbzgP/`。生成期间通过逐批日志核对进度。
- 原会话 CPU 审计退出 0，耗时 910.66 秒，核验 36,907 个唯一已评分观测和 G0 PASS。19:43:22（UTC+8）进入续跑保护窗口，A800 保护会话为 `tokenes-r-prompt-gpu3-20261211T114257Z`。共享 7B 切换前空队列，第三方 PID `3416668` 保留。14B 在 GPU 3 的 8003 及本机 18001 健康，入口复核 G0 PASS，只排入 7,093 个缺失键，串行生成。19:52 日志确认续跑已再写入 200 条，累计至少 37,107/44,000。续跑保护窗口最迟为 12 月 12 日 03:57:01（UTC+8），预留 450 秒给恢复，生成完成后自动恢复共享服务并审计。实时日志入口为 `tail -f tokenes_r/cache/formal-v6-g0-g2-001/gpu-20261211T114257Z/generate-1.log`。

### 2026-12-12 — V6 G0 与 G2 试点生成验收

- 01:01:15（UTC+8）补齐 7,093 条。01:02 恢复 GPU 3 的共享 7B，远端 8002 与本机 18000 验收通过。14:22 复核 7B 仍在线，第三方 PID `3416668` 保留，8003 和 18001 已关闭。运维证据在 `formal-v6-g0-g2-001/gpu-20261211T114257Z/`。
- 01:16:08 完成 `python -m tokenes_r.ops.formal_perturbations --output tokenes_r/cache/formal-v6-g0-g2-001 --report`，耗时 823.45 秒。续跑保护窗口、审计、总命令退出码均为 0，见 `formal-v6-g0-g2-001-resume.jXbzgP/`。G0 再核验为 21/200 道翻转，原序 Acc 为 104/200，扰动为 310/600。
- `summary.json` 记录 44,000 个唯一已评分观测，含 8,000 条原序、600 条 G0 扰动和 35,400 条其余扰动。43,954 条正常，13 条格式错误、33 条截断按冻结规则计零分。累计输入 163,192,748 token，输出 2,442,417 token。
- 独立逐条对照 `predictions.jsonl` 与 `contexts.jsonl` 的键、段落 ID、原排名、输入 token 及来源阶段，全部匹配。五组各 8,800 条，八档依次为 200、200、400、1,600、1,600、1,600、1,600、1,600 条。FRAMES-dev 全部 8,800 条预测与原始响应文本一致，沿用字符串评分。G2-A/B/C 判定、Judge 重评分、正式标签与路由训练待后续阶段。

### 2026-12-15 — V6 统一 14B Judge

- 用户验收 V6 G0 与 G2 生成，批准仅在这 44,000 条上比较候选 Semantic Acc。按 [启动说明](../runbooks/START.md) 在忽略目录 cache/p1-deps 恢复 ujson 5.10.0，使用原 vllm Python 3.12。共享 7B 在 GPU 3，原本机 18000 转发缺失，重建回环转发（tmux tokenes-r-shared-18000）并核对版本。第三方 NVML 3416668 占 2,143 MiB，保持原状。
- 从仓库根执行 python -m tokenes_r.ops.judge_inputs tokenes_r/cache/formal-v6-g0-g2-001 tokenes_r/cache/v6-judge-14b-001 退出 0。逐键验证原始回复、提取、旧三指标与分母。13 条格式错误与 33 条截断保留零分。43,954 条可评分输入按完整三字段去重为 16,019 条，实际 3,417,729 token。输入清单、映射和前后分布保存在独立运行目录。judge_run CPU 检查退出 0。
- 预定 10 条试跑及 160 条同输入的并发 1、2、4 各两轮。只在两轮逐个判定一致且均比串行快时选择更高并发。主批次独立请求。计划在 GPU 3 保护入口使用固定 5,400 秒上限，含恢复预留 450 秒，结束即归还。
- 原 27 项单测、Shell 语法、git diff --check 通过。16:35:30（UTC+8）本机 tmux tokenes-r-v6-judge-001 启动 bash tokenes_r/ops/prompt_compare_gpu.sh tokenes_r/cache/v6-judge-14b-001 5400 3416668 --judge-v6，窗口日志见 window.log 和 gpu-*。配置指纹 d42f6f7b7d592a947d4751773a4bc3bc08aa968a64d4f02abbb34e12da68b604。
- 001 的三个试跑各 10/10 正常，每轮随后的串行诊断到第 150 条时都触发 10 次异常上限，未发起主批次。例为 FALSE 后追加解释并在 16 token 截断。保留全部尝试，异常不给分。用两个异常输入单独检查 vLLM 的 guided_choice，两项均得到单词 FALSE，finish_reason 为 stop（接口能力检查，不入评分）。首阶段提交 9b7d70c 已经由本机既有代理的 GitHub SSH 443 推送并核对。
- 为严格实现限定词表，另建 v6-judge-14b-002，解码增加 guided_choice=["TRUE","FALSE"]，原模型、Prompt、temperature=0、top_p=1、max_tokens=16 保持不变。重新执行 judge_inputs，退出 0，cmp 验证 requests、mapping、input_profile 逐字节相同。指纹 655e569f704d7248d236cdacbd9dccda15c7d3b68ab094a23ce0ffeeba8e9012。考虑回环隧道单次往返，新增客户端 16、32 并发诊断，服务端最大同时执行序列数仍为 4。全部诊断、主请求从零开始。4 项新增单测通过。
- 001 退出 2，卡 3 的 7B 恢复成功，远端 8002 与本机 18000 复核通过，18001 关闭。16:42:40 复查 7B PID 3929060、第三方 3416668 与三个空队列后，以相同保护命令和 002 输出目录开始新窗口（tmux tokenes-r-v6-judge-002）。
- 002 首次保护窗口在 14B 启动后，本地 /version 超时，退出 1。未创建 Judge SQLite，已恢复共享 7B 并核验，专用转发已关。独立 judge_audit 重算 44,000 键与 16,019 个 token 序列，退出 0。为减少网络时延，服务验证最多尝试三次，新增通过专用 SSH 控制通道运行的无状态 A800 回环客户端，输入只传 token IDs 和执行参数，响应流在本机落库。journal 绑定两份执行源码。相同输入目录用 window2 日志重启。
- 002 第二窗口因轮询新 SSH 握手超时在服务就绪前停止，未启动评分。7B 恢复后复核三个空队列、卡 3 共享 PID 3931455 和第三方 PID 3416668。改为切换前先创建专用控制连接并复用，保留远端独立恢复和专用转发退出检查。34 项单测、Shell 语法和差异检查通过。下次窗口日志 window3.log。
- 第三窗口 14B 核验时隧道持续超时。经独立 SSH 触发远端恢复，关闭本轮专用转发，恢复日志与本机 7B 完整复核通过，窗口退出 1，仍未写入 Judge 库。自动审批拒绝包含覆盖脚本和传输完整输入包的命令，未执行。改用本地持久 HTTP，每次只发送单个 Judge 请求，所有数据与任务队列保留本机，恢复通过独立连接触发，服务核验保留全部检查，单次网络等待上限改为 30 秒。验证共享 7B PID 3933387，第三方 3416668 和空队列。CPU 预检与单测通过后用 window4.log 再启动。
- 16:56:51 开启 tmux tokenes-r-v6-judge-002d。16:57:03 开始保护窗口，第三方进程持续保护。14B 首次核验成功，10/10 约束输出试跑完成，逐条服务器分词一致，全部合法。再次执行 judge_audit 退出 0，完整输入与原始评分审计通过。35 项测试通过（含 HTTP 已发送字段、连接复用、单词解析、续跑、并发、抽样及配对区间）。
- 002 第四窗口两轮串行均为 160/160，耗时 49.00、53.39 秒。并发 2 两轮判定全同，耗时 36.54、34.93 秒。并发 4 首轮差 1 条，第二轮 97 条正常后连接故障累计 10 次，无主批次。GPU 保护于 17:03:16 正常发 TERM，专用 14B 等待两条失联连接超过 80 秒，原恢复状态为 recovery_failed。独立 SSH 核验专用 tmux、容器 PID、服务参数和空队列，INT 后仍未退出，再次核验后仅停止该窗口专用 PID 3934389，原恢复函数复核显存并重启共享服务。17:07:06 重新启动，17:08:23 已核对共享 PID 3936978、远端 8002、本机 18000、版本、缓存、分词、专用端口关闭及第三方进程保留。证据见 002/gpu-20261215T085651Z/second-restore.log 和 7b-recovered.json。
- 用户明确授权将仅含分词结果、校验标识、执行参数和代码的包放在 A800 项目私有 NAS，逐条保存并取回。使用新目录 v6-judge-14b-003，完整数据、映射和旧分仍只保存在本机。按 002 的 manifest 校验原始请求和映射，独立再次运行 judge_audit 成功。远端只发送匿名请求标识和 token 列表、抽样标识、解码参数和合成分词探针，没有数据集、预算、顺序、旧评分、检索或 Reader 推理。使用原 14B 启动与保护脚本，远端 CPU 执行器直接访问回环 8003。新运行标识 240c1996a1800804ebbac1daf7f4da3a49860da6860ee49d793069ba20ea05c9。35 项单测通过。001 有 30 次异常（10 个不同输入），002 有 10 次未评分基础设施错误。两轮没有主评分，所有输入在 003 重新发起。
- 远端项目目录 /nas/luoyichen/vllm-deploy/tokenes_r/tokenes-r-judge-v6-003（0700），本机 tokenes_r/cache/v6-judge-14b-003。分段续传后在 17:17:15 核对整体 tar 的 SHA-256（0ecbbf203a8d39ec213bd8d931634d30edbc63e4fd4e90a44df885bf5de5c69c），全部 8 项 checksums 通过，A800 Python 3.10.12 的执行指纹 e866b182a998509974cdc7099cb67585965cab2e57ba54f93ababbcd6a976cb2 与本机一致。保护窗口命令 bash judge_window.sh 5400 3416668，独立 tmux tokenes-r-judge-v6-003，见 latest 指向的 window.log。SSH 中断不影响逐条评分和自动恢复。
- 17:18:01（UTC+8）核验卡 3、7B 三队列为空、第三方 3416668 为 2,143 MiB，已启动远端 tmux，窗口目录 20261215T091801Z。10 条试跑正常，160 条输入各跑两次并发 1、2、4、16、32，1,600 条诊断均无输出或基础设施失败。两轮串行完全一致，并发 2 两轮全同，耗时 22.858/22.804 秒。其余三档各轮均有 1 条变化。选并发 2，实测 7.01 请求/秒，估计 16,019 条需 2,285.81 秒。17:22 进入主批次，前 50 条 7.1 秒。PowerEdge 的 tmux tokenes-r-judge-003-audit 只读远端进度，待任务及恢复均成功后校验回传、运行完成态续跑与 CPU 报告。查看本机日志用 tail -20 tokenes_r/cache/v6-judge-14b-003/audit.log。
- 补充盲评分表字段隔离和禁覆盖测试，36 项单测通过。完成态审计增加初次异常键覆盖、分词包复算、引擎分词与原序基线全 40 格核对。预先用实际 V6 映射和原序 CSV 验证，Acc、EM、F1 和平均输入 token 均匹配。
- 18:01:22 A800 完成全部 16,019 个主判定，请求与落盘合计 2,338.54 秒，6.85 次/秒，错误 0。GPU 保护即刻启动恢复，18:02 复核 exit.status=0、7b-restore.status=restored，独立 14B 退出、GPU 3 共享 7B（PID 3949392）重新上线，第三方进程 3416668 仍为 2,143 MiB。运行记录在远端 20261215T091801Z 子目录。
- 18:04:05 本机自动审计退出 0。回传包 SHA-256 为 5db800262f054d4f4b0efa54526632de299058908e1174439987a89f74a1ac50。远端与本机核验健康、身份、版本、缓存、分词和端口状态，证据保存在 003 的 received/ 与 7b-restored-service.json。主请求 4,061 个 TRUE、11,958 个 FALSE，输入 3,417,729、输出 32,038 token，160 个串行诊断键与主判定无差异。早期异常键均已覆盖。完成态执行 python -m tokenes_r.ops.judge_run --output tokenes_r/cache/v6-judge-14b-003 --deadline-epoch 1 显示 0 pending，SQLite 校验和不变。
- 用 judge_report 和 judge_plot 生成 [完整报告](../../results/judge/V6_JUDGE_RESULTS.md)、[90 行指标](../../results/judge/V6_JUDGE_METRICS.csv) 和两张图。44,000 条中 43,954 条有 Judge 映射，46 条沿用 Reader 协议零分。原 String Acc 36.62%，Semantic Acc 47.97%，差值 +11.35 个百分点，分数据集按题配对 bootstrap 95% 区间 [+9.57, +13.07]。HotpotQA G0 的四序旧翻转为 21/200，新翻转为 30/200。正式结论不变。
- 事后筛查发现 Judge 对部分拒答给出 TRUE。MuSiQue 和 FRAMES-dev 以 “Insufficient information” 开头的预测分别有 844/2,566 和 496/1,970 条获 TRUE。核验原始响应及 ID，保留全部判定，不以该筛查结果调整分数。无约束试跑中 150 个合法判定的不同输入均与正式判定相同。单独记录到报告，候选指标需经真人校准。
- 本机 cache/v6-judge-14b-003/ 含 manifest、input_profile、映射、judge_scores.jsonl、observations.jsonl、80 个分歧样例、500 道盲评题清单与空白表。独立 confirm.py 对照 44,000 个原键、16,019 个响应 ID、90 格指标、翻转与三份表，全部通过。报告复算前后原始评分、回填、盲评清单与评分表哈希一致。36 项单测通过，Shell 语法与差异检查通过。未覆盖历史结果，未开展 G2-A/B/C、标签构造或训练。下阶段按 [操作说明](../runbooks/JUDGE_RUNBOOK.md) 将空白表副本用于独立人工验证，不向评审披露自动结果。复查命令为 python -m tokenes_r.ops.judge_report tokenes_r/cache/v6-judge-14b-003，使用操作说明中的 Python 和 PYTHONPATH。
