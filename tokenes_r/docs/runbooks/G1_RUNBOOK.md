# G1 TFDS Wikipedia 20230601.en 与 BM25

五个数据集共用 FRAMES 原实验采用的 TFDS 清洗版英文 Wikipedia。问答数据集随附的文章只用于读取已有标注。旧 `20231101.en` 语料及索引留在 PowerEdge 的 `/media/data/hnu2021/dengxin/tokenes-r/wiki-20231101.en/`，旧结果见 [G1_DIAGNOSTIC.md](../../results/g1/G1_DIAGNOSTIC.md)。

## 1. 固定来源与存储

| 项目 | 核验结果 |
| --- | --- |
| 下载 | `gs://tfds-data/datasets/wikipedia/20230601.en/1.0.0/`。PowerEdge 实测匿名 HTTPS 对象列表为 200，带 generation 的首片 Range 为 206。 |
| 正式输入 | `train` 的全部 256 个 TFRecord，6,672,479 行，官方对象长度合计 21,454,952,088 字节。成品只含 `title` 与 `text`。 |
| 固定版本 | TFDS config `20230601.en`，dataset version `1.0.0`。每个对象固定 GCS generation、长度和 MD5。保留 GCS CRC32C 和本地计算的逐对象 SHA-256。 |
| 来源清单 | 规范化 `source-objects.json` SHA-256 为 `dff97977cbbebcb133f73d4a2e6c00888a782707daa39b4f71c220f56df3e3f0`。官方 `dataset_info.json` SHA-256 为 `20d20088b5e32b4f5ed019049b4e33258974f47cb45b63fcfc8e1cf39ab6ea10`。 |
| 本机位置 | 用户指定新语料和索引存放于 `/media/data/hnu2021/dengxin/tokenes-r/wiki-tfds-20230601.en-v1/`。2026-12-09 迁移前 `/media/data` 实测约 436 GiB 可用，`/media/hnu` 约 84 GiB。诊断留在仓库忽略的 `tokenes_r/cache/`。 |

[TFDS Wikipedia 目录](https://www.tensorflow.org/datasets/catalog/wikipedia#wikipedia20230601en) · [官方预处理元数据](https://storage.googleapis.com/tfds-data/datasets/wikipedia/20230601.en/1.0.0/dataset_info.json) · [FRAMES 作者说明](https://huggingface.co/datasets/google/frames-benchmark/discussions/12)

## 2. 构建与诊断协议

- 从 TFRecord 读取全文。以分片编号和分片内零起始行号构造稳定文章 ID。URL 从源标题生成；文章 ID 是 TFDS 记录标识。逐篇按 Python Unicode 空白切词，连续取 100 词、保留尾段，文章之间独立切分。段 ID 为 `20230601.en:<文章记录 ID>:<六位段序号>`。
- 在分段与建索引前，完整扫描冻结 FRAMES-dev 的唯一文章覆盖率，并计算逐题标注覆盖。沿用 URL 解码、移动站归一、去片段、NFC、下划线与空白归一、casefold 和碰撞处理。双方使用同一直接标题规则。旧指标从已保存的直接匹配记录复算。无法确认的标注保留在分母。若完整语料不可获取或覆盖低于 90%，停止本轮实验并汇报。
- 复用旧 G1 的 Python 3.12、JDK 21、Pyserini 1.2.0、Anserini 1.1.1、Pyjnius 1.6.1。以默认英文 analyzer 和 `storeRaw` 建索引。BM25 显式固定 `k1=0.9, b=0.4`。完整索引上线前核对文档数、Lucene CheckIndex 和文件 SHA-256。
- 在新索引上对 [冻结 1,000 题](../../g1_samples_v1.json) 各检索一次 Top-64。使用同一缓存的 `{0,1,2,4,8,16,32,64}` 前缀复算答案命中、证据召回和 k=16→64 收益。验收包括 1,000 条题键、每题 64 个唯一段 ID、原序、有限分数、正文、标题及来源。旧 Top-64 从历史缓存重放。
- 正式生成质量协议按标准答案计算 Acc、EM、F1，后续保留 FRAMES-dev 100 条人工盲评校准。L3 问题改写单独执行。正式 G0 和 G1 Reader 直接使用已验收缓存，执行和统计见 [正式 Reader 操作清单](FORMAL_READER_RUNBOOK.md)。

## 3. 执行和恢复

从仓库根目录用 Bash 执行。下面的环境路径复用旧 G1 的 PowerEdge 已验收运行环境。若环境放在不同位置，调整 `G1_ENV_ROOT` 和 `G1_UJSON`。

```bash
set -euo pipefail
umask 077
G1_PARENT=/media/data/hnu2021/dengxin/tokenes-r
G1_ROOT="$G1_PARENT/wiki-tfds-20230601.en-v1"
G1_ENV_ROOT="$G1_PARENT/wiki-20231101.en"
G1_OLD="$PWD/tokenes_r/cache/g1-diagnostic-001"
G1_RUN="$PWD/tokenes_r/cache/g1-tfds-20230601.en-001"
G1_UJSON=/tmp/tokenes-r-p1-deps.s6ohAo
G1_PYTHON="$G1_ENV_ROOT/env/bin/python"
G1_PLOT_PYTHON=/home/dengxin/miniconda3/envs/adaptiverag/bin/python
export JAVA_HOME="$G1_ENV_ROOT/jdk" PATH="$G1_ENV_ROOT/jdk/bin:$PATH"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$G1_UJSON${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$G1_ROOT" "$G1_RUN"
ionice -c2 -n7 nice -n 10 python3 -m tokenes_r.ops.wiki_tfds_download "$G1_ROOT" --workers 12 \
  >> "$G1_ROOT/download.log" 2>&1
"$G1_PYTHON" -m tokenes_r.ops.wiki_tfds_coverage --root "$G1_ROOT" --old "$G1_OLD" --output "$G1_RUN"
ionice -c2 -n7 nice -n 10 "$G1_PYTHON" -m tokenes_r.ops.wiki_tfds_build \
  --root "$G1_ROOT" --diagnostic "$G1_RUN" --workers 6 >> "$G1_ROOT/build.log" 2>&1
g1_resume=()
if [[ -f "$G1_RUN/bm25/run.sqlite3" ]]; then g1_resume=(--resume); fi
"$G1_PYTHON" -m tokenes_r.ops.wiki_tfds_retrieval \
  --root "$G1_ROOT" --diagnostic "$G1_RUN" "${g1_resume[@]}"
"$G1_PYTHON" -m tokenes_r.g1_recall --sample "$G1_RUN" --retrieval "$G1_RUN/bm25/retrieval.jsonl"
"$G1_PYTHON" -m tokenes_r.g1_recall --sample "$G1_RUN/20231101.en-direct" \
  --retrieval "$G1_OLD/bm25/retrieval.jsonl"
"$G1_PYTHON" -m tokenes_r.ops.wiki_tfds_compare "$G1_RUN"
MPLCONFIGDIR="$G1_RUN/mpl-cache" "$G1_PLOT_PYTHON" -m tokenes_r.ops.wiki_tfds_plot "$G1_RUN"
```

- 下载重跑复核已发布文件的 GCS 长度与 MD5，未下载完的文件从 `.part` 续传，失败数据留存排查。全部对象通过后发布 `source-sha256.txt`。
- `coverage_gate.json` 保存实测分母和门槛判定。源分片按 4 片一组独立分段并建索引。每组保留记录、哈希、文档数和构建日志，并原子发布可恢复分片。最终索引在 `tfds-20230601.en-v1-index/index`，统一计算全量语料的 BM25 统计。
- 检索增量保存在 SQLite。相同配置恢复时复用已验收记录，只重试失败或缺失的键。最终对照见 `comparison.md`、`comparison.csv`、`curves.csv`、`curves.png` 和逐题记录。绘图使用预装 Matplotlib 的 CPU 环境。当前实测与运行范围见 [PROGRESS.md](../history/PROGRESS.md)。

本轮实测汇总及逐预算新旧对照见 [G1_TFDS_DIAGNOSTIC.md](../../results/g1/G1_TFDS_DIAGNOSTIC.md)。
