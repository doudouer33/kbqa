# G1 Wikipedia 20231101.en 语料与 BM25 准备

在已确认的 PowerEdge 专用存储目录构建并运行 Pyserini，把该目录设为 `G1_ROOT`。部署及实际耗时见 [PROGRESS.md](PROGRESS.md)。

## 1. 来源、规模与机器选择

| 项目 | 2026-12-08 核查结果 |
| --- | --- |
| 官方来源 | `wikimedia/wikipedia` 的 `20231101.en/train`，revision `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`。41 个 Parquet 分片，6,407,814 行，字段 `id, url, title, text`。原始文件总计 11,630,929,031 字节（10.83 GiB）。HF 报告解码后 20,254,034,191 字节（18.86 GiB，含其他字段）。 |
| 可复用资源 | 在仓库、本机候选存储与 A800 用户 NAS/缓存中未找到可核实的同 revision 数据、分段产物或索引。已有 HotpotQA 2017 ES 与 DPR 100 词语料/ES 属其他版本。存在同版本产物时，应凭源分片哈希、切段规则和索引版本验收。 |
| PowerEdge | 本地 XFS 实查可用约 505 GiB，适合存放构建中间文件及索引。 |
| A800 / NAS | A800 本地临时盘实查余约 4.40 GiB。NAS 可作为后续归档候选，用户配额和 I/O 尚未核实。 |

以约 19 GB 文本和 5.5–7 字节/词估算为 27–35 亿词。考虑逐文章保留尾段，预算按约 **3,000–4,200 万段**，未压缩 JSONL 约 **25–35 GiB**。打开 `storeRaw` 的 BM25 索引暂按 **18–40 GiB**，具体取决于词项与原文压缩率。这两项是容量预算。后续可先用首个完整分片记录 `words`、`passages`、JSONL 和索引字节数，按文章及文本规模更新估算。峰值同时容纳原始 Parquet、JSONL、分片索引、合并索引及临时文件和环境，建议预留 **160–200 GiB**。PowerEdge 的本地 XFS 空间充足，且能避免 NAS 索引构建、检索的随机 I/O 延迟。NAS 的全局空间数据只用于判断挂载规模。

[固定语料文件](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.en) · [官方语料规模](https://datasets-server.huggingface.co/size?dataset=wikimedia%2Fwikipedia) · [旧 DPR 索引构建配置](https://github.com/castorini/pyserini/blob/master/pyserini/resources/index-metadata/index-wikipedia-dpr-20210120-d1b9e6-readme.txt)

## 2. 段落与环境

每篇文章独立按 Python Unicode 空白切词，从词 0 开始取连续、不重叠的 100 词片段，尾段保留，空白文章计数后不产出段。`id` 为 `20231101.en:<源 article id>:<六位从 0 开始的段序号>`。正文作为 `contents` 供 BM25 使用，`title`、`article_id` 和 `url` 保留在 `storeRaw`，方便返回正文、计算文章级覆盖和追溯。保持默认英文 analyzer，初始索引只存倒排所需字段与原始 JSON；使用训练/验证数据及 FRAMES-dev 做后续证据覆盖和检索验收。源文件、分段版本、行数、输出校验和及环境版本随产物保留。

使用 **JDK 21、Pyserini 1.2.0（Anserini 1.1.1）、PyArrow 17.0.0**。正式构建已验收 Python 3.12 和 Pyjnius 1.6.1。准备独立环境至 `$G1_ROOT/env`，设置 `JAVA_HOME` 指向 JDK 21，或在该根目录下使用 `jdk`。干净环境可用 Conda 或 Python venv，安装所需版本后运行 `python -m pip check` 并保存依赖锁。构建入口核对 Pyserini 自带的已验收 Anserini jar SHA-256。

[Pyserini 1.2.0 兼容性](https://pypi.org/project/pyserini/1.2.0/) · [Pyserini 1.2.0 建索引说明](https://github.com/castorini/pyserini/blob/pyserini-1.2.0/docs/usage-index.md)

## 3. 下载、分段和构建

从仓库根目录运行，`G1_ROOT` 为已确认的目录，`G1_QUESTIONS` 指向冻结的 P3 HotpotQA train 200 题 `questions.jsonl`。下载和构建可以在两个终端中并行，先启动下载。以下命令使用 Bash，在专用目录保留原始文件、分段、分片索引、最终索引和日志。

```bash
umask 077
: "${G1_ROOT:?需要已确认的 G1 存储目录}"
mkdir -p "$G1_ROOT"

# 终端 1
G1_DOWNLOAD_WORKERS=8 /usr/bin/time -f 'wall_seconds=%e exit=%x' \
  ionice -c2 -n7 nice -n 10 bash tokenes_r/ops/wiki_download.sh "$G1_ROOT" \
  >> "$G1_ROOT/download.log" 2>&1

# 终端 2
: "${G1_QUESTIONS:?需要冻结的 P3 HotpotQA train questions.jsonl}"
G1_WORKERS=4 /usr/bin/time -f 'wall_seconds=%e exit=%x' \
  ionice -c2 -n7 nice -n 10 bash tokenes_r/ops/wiki_build.sh "$G1_ROOT" "$G1_QUESTIONS" \
  >> "$G1_ROOT/build.log" 2>&1
```

- 下载入口固定 revision，验证 41 份文件的长度和 LFS SHA-256。重跑时复核已完成分片并续传 `.part`。不合格的完整 `.part` 留存以供排查。
- 构建入口按已发布分片开始切分、校验及建索引。每片在通过文档数核验后原子发布，重跑复核源文件、分段输出哈希、索引配置指纹及索引文档数。以唯一文章 ID 数和源行数核对全量覆盖。构建和下载分别持有专用锁。
- 合并固定顺序的 41 个 Lucene 分片，统一使用全语料统计量。最终索引发布前运行 Lucene `CheckIndex`，记录文档数与索引文件哈希。中断时重新执行同一入口，已完成分片可复用，未发布目录保留。合并与完整性检查通过后发布 `natural-v1/index`。
- 用同环境的 `LuceneSearcher` 显式设置 BM25 `k1=0.9, b=0.4`。合成查询预热后，逐题检索一次 top-64。校验 64 个唯一段落、排序、分数及原始 JSON，保存 `top64-v1/retrieval.jsonl` 和延迟/吞吐汇总。Pyserini 导入时初始化的可选 OpenAI 客户端使用回环占位配置，查询由本地 Lucene 执行。

正式 G1 的证据覆盖诊断只用训练/验证及 FRAMES-dev，按方案统一以规范化文章标题对齐。`article_id` 和 URL 保留作追溯，无法对齐的标注与重定向单列。自然语料覆盖判定及可能的 gold-enriched 语料按正式方案执行，涉及语料变更时另外保存语料身份和构建产物。正式 G0 使用 G1 最终确认的统一语料复核。G1 本轮状态见 [PROGRESS.md](PROGRESS.md)。

已验收索引上的 1,000 题诊断、产物路径、离线重放及裁判准备见 [G1_DIAGNOSTIC.md](G1_DIAGNOSTIC.md)。重放固定前缀时直接使用已完成的检索缓存。

[Lucene `IndexWriter.addIndexes`](https://lucene.apache.org/core/10_2_2/core/org/apache/lucene/index/IndexWriter.html)
