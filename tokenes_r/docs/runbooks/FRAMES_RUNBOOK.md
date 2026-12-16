# FRAMES 项目内划分与 G0′

Google 发布的 `google/frames-benchmark` 只有一个 `test` split，共 824 条。`frames_split_v1.json` 冻结的是 **TokenES-R 自定义划分**。用户于 2026-12-08 批准先将原始稳定整数行 ID 升序排列，再用 Python `random.Random(42).sample` 无放回抽取 200 个 ID。其余 624 个 ID 升序排列，用一个重新初始化的 `random.Random(42)` 打乱，再依序分成 125、125、125、125、124，记录在 `test_folds`。各折内部保存为升序清单。冻结后按同一清单执行。

正式 FRAMES 五折在当前测试折上做折外评估。每折只用其他数据集训练题、FRAMES-dev 和另外四个 FRAMES-test 折训练，超参数沿用正式方案在允许的训练验证折和 FRAMES-dev 中选定。E4 的路由器训练完全留出 FRAMES。G0′ 的五折是 200 个 dev ID 内另做的五个 40 题评估折。

原始文件 `test.tsv` 固定在 revision `58d9fb6330f3ab1316d1eca12e5e8ef23dcc22ef`，SHA-256 为 `4255093c93b595b5b04c7c8dde290b48ec87d72ca0fb0b760d9dd02740d669ff`。TSV 首列为空列名，HF Viewer 显示为 `Unnamed: 0`。`Prompt` 为问题，`Answer` 为答案，`reasoning_types` 为 `|` 分隔的多标签，`wikipedia_link_1` 至 `wikipedia_link_11+` 与 `wiki_links` 给出人工标注文章。统计按 `wiki_links` 中的 URL，展开合写的链接、去除同题规范化重复，并保留不同语言版本。协议中引用的 2–15 篇为论文描述。固定 TSV 中的 8 道合写链接题在项目 test，展开后 test 的最大标注数为 23。缩写链接及搜索形式标注按已发布定位符计数，实际能否映射为快照文章是后续覆盖诊断。

[固定版原始文件清单](https://huggingface.co/datasets/google/frames-benchmark/tree/58d9fb6330f3ab1316d1eca12e5e8ef23dcc22ef) · [FRAMES 人工标注与数据统计](https://arxiv.org/html/2409.12941v3#S2)

## 复核命令

从仓库根目录用 Bash 执行，使用既有 Python 3.12 和 CPU Torch 环境。需要 NumPy、SciPy 和 Transformers。只为统计两组文章数和推理类型分布读取 test 元数据。G0′ 模型输入只含 dev 的 `Prompt`，监督为每题标注文章数。冻结 MiniLM 权重后用 attention-mask 均值池化、L2 归一化和固定 `alpha=1` 岭回归。输出一题一条折外预测，按题对已生成的 `(gold, prediction)` 进行 10,000 次配对 bootstrap（seed 42、双侧百分位区间）。区间描述这一批折外预测的抽样变动。

```bash
set -euo pipefail
mkdir -p tokenes_r/cache
work=$(mktemp -d tokenes_r/cache/frames-gate0-verify.XXXXXX)
revision=58d9fb6330f3ab1316d1eca12e5e8ef23dcc22ef
curl -fLsS --retry 2 "https://huggingface.co/datasets/google/frames-benchmark/resolve/$revision/test.tsv" -o "$work/test.tsv"
python -m tokenes_r.frames_gate0 freeze --source "$work/test.tsv" --manifest "$work/recomputed-split.json"
cmp tokenes_r/frames_split_v1.json "$work/recomputed-split.json"

model_revision=1110a243fdf4706b3f48f1d95db1a4f5529b4d41
mkdir "$work/minilm"
for file in config.json model.safetensors special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt; do
  curl -fLsS --retry 2 "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/$model_revision/$file" \
    -o "$work/minilm/$file"
done
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -m tokenes_r.frames_gate0 distributions --source "$work/test.tsv" \
  --manifest tokenes_r/frames_split_v1.json --output "$work/distributions.json"
python -m tokenes_r.frames_gate0 diagnose --source "$work/test.tsv" \
  --manifest tokenes_r/frames_split_v1.json --model-dir "$work/minilm" --output "$work/oof.json"
```

2026-12-08 的完整分布、验收和结果见 [PROGRESS.md](../history/PROGRESS.md)。模型与输出位于 Git 忽略目录 `tokenes_r/cache/`。最低复核依赖和实测版本随运行记录保存。

[冻结 MiniLM 修订版](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)
