# G1 自然语料证据覆盖与召回

2026-12-09 · `g1-diagnostic-001` · 5 个数据集各 200 题。实验输入来自训练集和已冻结的 FRAMES-dev。正式 G1 判定仍需统一语料决策和 FRAMES-dev Reader 质量曲线。

这份报告记录旧 `20231101.en` 索引的历史运行及当时的提案。现行 TFDS 语料和标准答案评价协议见 [G1_RUNBOOK.md](../../docs/runbooks/G1_RUNBOOK.md)。

## 样本与检索口径

| 数据集 | 采样来源与候选池 | 标准答案与证据 |
| --- | --- | --- |
| NQ | DPR `nq-train.qa.csv`，79,168 条 | 问题及发布的答案列表；DPR QA 版无统一金标准文章，以答案出现作代理 |
| TriviaQA | DPR `trivia-train.qa.csv.gz`，78,785 条 | 问题及发布的答案别名；使用与 NQ 相同的代理 |
| HotpotQA | 官方 `hotpot_train_v1.1.json`，90,447 条 | 原始 `_id`、`question`、`answer`，以 `supporting_facts` 的标题去重；清单逐条与 P3 一致 |
| MuSiQue | 官方 v1.0 MuSiQue-Answerable `musique_ans_v1.0_train.jsonl`，19,938 条 | 原始 `id`、问题、标准答案及别名；`is_supporting` 段落下标与问题分解的证据下标一致，标题去重 |
| FRAMES | 官方固定 TSV 824 条中的项目内 FRAMES-dev 200 条 | 原始行 ID、`Prompt`、`Answer`、`wiki_links` 与编号标注列；两套文章定位符逐题核对一致 |

NQ 和 TriviaQA 使用 DPR 官方单独发布的 QA 训练文件。它们提供数据集的开域 QA 训练划分，ID 为固定源中的从 0 开始逻辑记录号。用 Python `random.Random(42)` 在排序 ID 上无放回抽取；MuSiQue 用原始字符串 ID，HotpotQA 与 FRAMES 沿用现有冻结顺序。五组各有 200 个唯一 ID 和 200 个不同问题字符串。FRAMES 划分复核仅比较冻结行 ID 和折清单，解析标注与运行实验限 dev 的 200 道。四个训练数据集读取各自的训练文件。最终测试题未用于诊断和调参。来源、SHA-256 及固定 qid 详见 [冻结清单](../../g1_samples_v1.json)。[DPR 发布文件](https://github.com/facebookresearch/DPR/blob/main/dpr/data/download_data.py) · [HotpotQA 官方发布](https://github.com/hotpotqa/hotpot) · [MuSiQue 官方发布](https://github.com/stonybrooknlp/musique#data) · [FRAMES 冻结源](https://huggingface.co/datasets/google/frames-benchmark/tree/58d9fb6330f3ab1316d1eca12e5e8ef23dcc22ef)

沿用已验收的 `20231101.en`、Pyserini 1.2.0、Anserini 1.1.1、JDK 21.0.13.1、默认英文 analyzer 和 BM25 `k1=0.9, b=0.4`。HotpotQA 200 条直接从已验收缓存导入，其他 800 道各执行一次本地查询。1,000/1,000 题各保存 64 个唯一段落 ID，按原顺序保留分数、文章 ID、标题、URL 和原正文。检查索引发布清单中的文件哈希，复用运行返回 0 条新增记录且缓存哈希一致。

- 答案命中沿用 HotpotQA 归一化，对段落正文逐段作标准答案子串匹配。另报完整词序列检查。短别名、`yes`/`no` 和数字可能偶然匹配，答案重述或计算则可能导致字面漏计。
- NQ、TriviaQA 的证据召回即答案代理命中率。其余三组的文章证据按每题去重后的标注匹配。微平均为命中标注次数除以总标注次数，宏平均为逐题命中比例的均值，同时给出至少命中一篇及命中全部的题数。快照缺失和不可解析的标注留在分母内。k=0 的检索证据为空。
- 标题对齐先解码 FRAMES URL、归一移动站域名、去掉文章片段定位，再做 Unicode NFC、下划线转空格、空白折叠及 casefold。遇到 casefold 碰撞时，只接受标注拼写唯一精确匹配的源标题。保留标点和语言。扫描全部 41 个 Parquet 的 `id/title`，用唯一源文章 ID 核对缓存标题。针对未直接匹配的英语 FRAMES-dev 标注，于 2026-12-09 查询 MediaWiki 元数据排查重定向、改名和编码错误。只有页 ID 在冻结 Parquet 中找到时才计覆盖。现行 API 不能还原 2023-11-01 当日的重定向状态。HotpotQA 和 MuSiQue 仅使用快照标题，报告中其未匹配项包含可能的别名及快照缺页。[MediaWiki Query API](https://www.mediawiki.org/wiki/API%3AQuery)

## FRAMES-dev 的自然快照覆盖

**497/621（80.03%），低于 90%**。仅标题直接匹配为 492/621（79.23%）。另外 1 个现行重定向、3 个同页 ID 改名及 1 个双重 URL 编码修复均在冻结 Parquet 中找到了源文章。三条现行重定向中还有两条目标缺页，归入缺页。对原始 639 次链接标注做同题去重后留下 638 次标注，覆盖 506/638（79.31%）。200 题中 105 题覆盖全部、93 题覆盖部分、2 题一篇未覆盖。

| 每题覆盖比例 | 0 | 1/5 | 1/4 | 2/7 | 1/3 | 1/2 | 3/5 | 2/3 | 5/7 | 3/4 | 4/5 | 5/6 | 7/8 | 9/10 | 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 题数 | 2 | 1 | 1 | 1 | 10 | 37 | 2 | 25 | 2 | 8 | 3 | 1 | 1 | 1 | 105 |

- 124 个未匹配定位符中，122 对应现行英语主命名空间页面，但其标题和现行页 ID 在冻结 Parquet 中均未出现。它们中 119 个最早可见修订早于快照，115 个页 ID 低于一百万。抽查 `Eiffel Tower`、`FIFA World Cup` 等，在源 Parquet 对齐和 Lucene 首段 ID 直查均缺失。此结果与数据集发布页的缺页报告相符，缺页发生在本地索引的输入层。原 dump 与发布转换之间的缺失环节尚待定位。[数据集缺页讨论](https://huggingface.co/datasets/wikimedia/wikipedia/discussions/59)
- 122 个缺页中有 3 个页面的最早可见修订晚于快照，包括 `Tyson Fury vs. Oleksandr Usyk`（2023-11-16）、`Alvania belgica`（2024-02-04）、`Victory Salute (statue)`（2024-05-14）。现行修订元数据作为时效信号。其余两处定位符分别为 Simple English 维基的 `Video assistant referee` 及英语分类页 `Category:Summer Olympics in London`。
- `2021 French Open – Men's singles` 的原链接重复编码了撇号。保留原链接，额外解码后用 MediaWiki 页 ID `67514785` 反查冻结快照，补正了初查的一个标题漏配。现行重定向和改名只用于定位已存正文。

## 固定前缀曲线

### 答案命中率（%）

| 数据集 | 0 | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 16→64（百分点） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NQ | 0 | 18.5 | 29.5 | 36 | 45 | 53 | 59 | 68.5 | +15.50 |
| TriviaQA | 0 | 44 | 53 | 63 | 71 | 76 | 81 | 81.5 | +5.50 |
| HotpotQA | 0 | 30 | 42.5 | 48.5 | 56.5 | 63 | 68 | 72 | +9.00 |
| MuSiQue | 0 | 9 | 11 | 14 | 19.5 | 26.5 | 31 | 42 | +15.50 |
| FRAMES-dev | 0 | 6 | 8 | 9 | 12 | 16 | 19.5 | 24 | +8.00 |

### 证据召回微平均（%）

| 数据集 | 0 | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 16→64（百分点） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NQ | 0 | 18.5 | 29.5 | 36 | 45 | 53 | 59 | 68.5 | +15.50 |
| TriviaQA | 0 | 44 | 53 | 63 | 71 | 76 | 81 | 81.5 | +5.50 |
| HotpotQA | 0 | 21.5 | 26.75 | 34.75 | 39.75 | 47 | 51.25 | 56 | +9.00 |
| MuSiQue | 0 | 7.84 | 11.33 | 15.03 | 19.61 | 23.31 | 26.36 | 30.94 | +7.63 |
| FRAMES-dev | 0 | 6.27 | 9.25 | 13.32 | 16.14 | 22.26 | 26.02 | 31.66 | +9.40 |

| 数据集 | k=64 完整词序列答案命中 | k=64 文章匹配/标注次数 | 文章召回宏平均 k=16→64 | k=64 至少一篇 | 全部命中 k=16→64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| NQ | 135/200 | — | — | — | — |
| TriviaQA | 162/200 | — | — | — | — |
| HotpotQA | 139/200 | 224/400 | 47% → 56% | 163/200 | 46 → 61/200 |
| MuSiQue | 77/200 | 142/459 | 24.33% → 32.5% | 124/200 | 6 → 15/200 |
| FRAMES-dev | 36/200 | 202/638 | 26.04% → 35.08% | 142/200 | 11 → 16/200 |

NQ 从 k=16 到 64 多命中 31 题。TriviaQA 多命中 11 题，10 题在 k=32 前取得；完整词序列口径下多命中 17 题。三个标题对齐数据集均增加文章证据，提升幅度介于 7.63 和 9.40 个百分点。MuSiQue 与 FRAMES 全部证据命中的题仍只有 15 和 16 道。对快照中已有的标注次数，k=64 分别只找回 HotpotQA 的 224/329、MuSiQue 的 142/374、FRAMES 的 202/506。FRAMES 的 436 次未召回标注中，132 次快照未覆盖，304 次已有文章但未进 top-64。这两类差距影响不同，即使补齐缺页，排序仍需后续检查。

FRAMES-dev 有 28 题的题面明确提到快照之后的年份，23 题的标准答案未命中；扩大为显式年份和时效词的并集后为 36 题、28 次未命中。这些标记用于后续时效性复核。NQ、TriviaQA、HotpotQA 和 MuSiQue 使用同一筛查规则，标记 3／2／5／7 题，其中答案未命中 0／1／2／4 题。

可逐题复查时效性与字面匹配。NQ `18289` 问相对于提问时点的下一次美国日食，固定答案为 `April 2024`。`13238` 的日均石油产量属于可变统计量。两题均未命中标准答案，无法单凭检索确定当期事实。NQ `11395` 排名第 3 的段落明确给出 Ashley Greene 演 Alice，但未逐字出现完整标准答案 `Ashley Michele Greene`。FRAMES-dev `70` 要求 2024 年 8 月的维基人口数据和差值，两篇金标准文章都缺，答案字面、计算步骤和文章召回需要分别解释。时效关键词只是筛查信号，所有题目留在固定清单。

## 缺页处理提案

1. 优先核查同日原始 Wikimedia `enwiki` dump 或可追溯归档。对完整主命名空间按固定提取规则做非定向修复，并在候选语料清单上登记页 ID、标题、源分片、revision、提取版本和正文哈希。此路径可补救早期页面集体缺失，同时保持统一的 2023-11-01 截止日。是否还能取得同日归档、以及缺失发生在原 dump 还是发布转换，尚待核实。使用独立语料身份和索引路径。[Wikimedia dump 文件说明](https://meta.wikimedia.org/wiki/Data_dumps/What%27s_available_for_download)
2. 若同日非定向修复不可行，按 v2 讨论独立的 gold-enriched 对照。白名单由训练数据和 FRAMES-dev 的缺页审计生成，按站点、页 ID 和历史 revision 去重，优先取不晚于 2023-11-01 的正文。快照后页面、非英语页面和非文章标注逐项记录，跨时间或跨语言补法须先冻结。最终测试金标准不进入白名单。记录候选索引的语料、分段、BM25 与输出哈希，为全部方法共享，披露补入篇数、选择依据和自然索引对照曲线。补入后仍需重新测 top-64 召回和 Reader 质量。

## Reader 和裁判准备

- 以 `(dataset, split, qid)` 连接 `questions.jsonl` 和 `bm25/retrieval.jsonl`，先核对检索及候选语料身份。`g1_retrieval.reader_prefix(row, k)` 直接给 `adapters.prompt_messages` 和 `OpenAIReader.observe` 提供 `title/text` 段落，k=0 给空列表。导入端把验收记录中的 `contents` 映射为 `text`。现行 `g0 run` 是旧 ES top-8 入口，正式运行需要使用冻结前缀的入口及正式运行身份。
- CPU 预检逐文件匹配 P3 的两套 tokenizer，并对 1,000 题分别渲染 k=0 和 64。7B、14B 均为 0 超限，最大输入 177 和 14,487 tokens，另留 256 输出。用一条实际 HotpotQA 缓存和模拟 transport 对两套 Reader 验证八档的请求、原序、token 检查及主评分。沿用 V4 `g0-en-v4-two-lines`、两套 P3 权重 release、非流式 `temperature=0, top_p=1, n=1, max_tokens=256`、32,768 上下文和 90 秒超时。非 FRAMES 沿用冻结末行提取与 `strict-final-line/p3-provisional-v1`；FRAMES 的主正确性由盲评 72B 裁判确定。[冻结 P3 协议](../../docs/protocol/P3_PROTOCOL.md)
- 官方 `Qwen/Qwen2.5-72B-Instruct` BF16 revision `495f39366efef23836d0cfae4fbe635880d2be31` 的清单覆盖 37 个 safetensors 分片，共 145,412,519,312 字节（约 135.4 GiB）。分片集合与张量索引相等，官方树含逐片 LFS SHA-256。PowerEdge 和 A800 已查模型及用户缓存目录内未发现 checkpoint。A800 的四张 80 GiB 卡有 NVLink，盘点空闲分别为 29,349／47,449／69,684／8,661 MiB。BF16 TP=4 平均每卡仅权重约 34.7K MiB，另需 KV cache、运行时及通信余量，当前占用无法支持。NAS `df` 为全局容量，用户配额未核实；容器根盘仅约 4.4 GiB。后续应在获准资源窗口校验 NAS 权重哈希，核对驱动 470.161.03 与候选 vLLM/CUDA 的兼容性，现有 `0.6.1.post1+cu118` 没有为该 72B TP=4 配置做过验收。[Qwen 官方权重目录](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct/tree/495f39366efef23836d0cfae4fbe635880d2be31) · [vLLM 72B 部署参考](https://recipes.vllm.ai/Qwen/Qwen2.5-72B-Instruct)
- 人工校准方案使用未来 FRAMES-dev 生成结果的 100 条盲抽样，记录 seed 和抽样清单，覆盖不同 k、题型及正确性预判，抽样尽量避免重复问题。人和 72B 都只见问题、标准答案和提取后的预测，隐藏 k、方法、Reader、排序、检索段落和彼此标签。两位标注者独立按语义等价、数值单位、日期及多项答案完整性判定，分歧由第三人裁决。报告原始一致率、人工共识对 72B 的混淆矩阵、误判类型及不确定项。先用 FRAMES-dev 冻结裁判提示、模型 release、解析与失败处理，再进入正式质量评估。

## 产物与复核

本机运行目录为 `tokenes_r/cache/g1-diagnostic-001/`。Git 保存不含正文的冻结样本 ID 清单及诊断方法与汇总。问题正文、检索和逐题产物在本机忽略目录。

| 路径 | 内容 |
| --- | --- |
| `samples.json`、`questions.jsonl` | 五组来源、split、seed、1,000 个 ID、标准答案和金标注 |
| `bm25/manifest.json`、`bm25/retrieval.jsonl`、`bm25/run.sqlite3` | 1,000 条有序 top-64、检索身份和增量记录 |
| `article_coverage.jsonl`、`article_coverage_manifest.json`、`wikimedia_resolution.json` | 快照文章对齐、缺失类别及 MediaWiki 原始响应 |
| `per_question_coverage.jsonl`、`summary.json`、`curves.csv`、`curves.png` | 八档逐题证据、各数据集分母及曲线 |
| `reader_preflight.json`、`judge-readonly-inventory.log`、`qwen72b-source-tree.json` | 离线 Reader 预检、A800/权重盘点 |
| `artifacts.sha256`、`independent-audit.log` | 产物哈希、逐题/逐档复核 |

从仓库根执行。`G1_ROOT` 是已经验收的语料根目录，`G1_RUN` 指向本轮产物。离线从已保存的匹配记录和缓存复算，沿用本机 CPU 环境中已安装 `ujson` 的 `PYTHONPATH`。

```sh
: "${G1_ROOT:?请设置已验收的 G1 根目录}"
G1_RUN=tokenes_r/cache/g1-diagnostic-001
"$G1_ROOT/env/bin/python" -m tokenes_r.g1_recall --sample "$G1_RUN" --retrieval "$G1_RUN/bm25/retrieval.jsonl"
```

固定样本重建使用 `python -m tokenes_r.g1_samples`，显式传 `--nq`、`--trivia`、`--hotpot`、`--musique`、`--frames`、`--split`、`--p3` 和新的 `--output`。从 `g1_samples_v1.json` 核对各个来源哈希、顺序和样本正文哈希。检索命令为 `python -m tokenes_r.g1_retrieval --sample "$G1_RUN" --wiki "$G1_ROOT" --output "$G1_RUN/bm25" --resume`，其中 `JAVA_HOME` 指向 `$G1_ROOT/jdk`。诊断复算优先用上面已落盘的匹配记录；再次运行 `g1_coverage` 时以独立输出目录留档，并记录 live 重定向对齐日期。Reader CPU 预检用 `python -m tokenes_r.ops.g1_reader_preflight --sample "$G1_RUN" --retrieval "$G1_RUN/bm25/retrieval.jsonl" --p3-manifest tokenes_r/cache/g0/p3-provisional-001/manifest.json --output "$G1_RUN/reader_preflight.json"`，使用 P3 的 CPU Transformers 环境、`HF_HUB_OFFLINE=1` 和 `CUDA_VISIBLE_DEVICES=''`。
