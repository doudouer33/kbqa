# G2 双评分 CPU 复现

从 kbqa 根目录运行。使用新的忽略目录，保留原运行。PowerEdge 实测 Python 3.13.13、Torch 2.7.1+cu118、Transformers 5.15.1、NumPy 2.5.1、SciPy 1.18.0。模型权重 SHA-256 为 `b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38`。

```bash
set -e
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6
py=/media/data/conda/dengxin/DrKnow_base/bin/python
cache=tokenes_r/cache
work=$(mktemp -d "$cache/g2-XXXXXXXX")
export MPLCONFIGDIR="$work/mpl"
"$py" -m unittest discover -s tokenes_r/tests -p test_g2.py
nice -n 10 "$py" -m tokenes_r.routing.encode /media/hnu/LLM/bge-m3 \
  "$cache/formal-v6-g0-g2-001/questions.jsonl" "$work/features.npz"
"$py" -m tokenes_r.experiments.g2.train "$cache" "$work/features.npz" "$work/run1"
"$py" -m tokenes_r.experiments.g2.report "$work/run1" "$work/tables"
"$py" -m tokenes_r.experiments.g2.plot "$work/tables"
for f in "$work"/tables/*.csv; do cmp "$f" "tokenes_r/results/g2/${f##*/}"; done
```

首次运行目录为 `tokenes_r/cache/g2-1216`。已有 features.npz 时可复用并为训练指定新目录。run1/manifest.json 保存输入哈希和环境，J1.npz、String.npz 含问题键、折号、标签、概率、分数和原序查表矩阵。档位编码从 0 到 7，对应 0、1、2、4、8、16、32、64 段。按 [PLAN](../../PLAN.md) 执行，汇总见[试点结果](../../results/g2/REPORT.md)。

- 只读冻结的 formal-v6-g0-g2-001、v6-judge-14b-003 和 g1-tfds-20230601.en-001。校验 Reader 导出、映射、J1 输出和 BM25 哈希，按 dataset、split、qid、k、order_id 和 14b 校验完整性。预测异常不补分。
- A 组高档取 0–3，B 组取 4–7，低档共享穷举。单次取 0 与 4，k=2 取 0 与 1，k≤1 共享。L6 高档用样本标准差除以 2，低档标准误为零。每题各高档独立有放回重抽 4 次，重复 200 轮。L5 对实际观测使用样本标准差，单观测取零。硬标签并列选最小档。
- 每组每折 40 题，其余共 800 题训练。同一冻结 CLS 经 L2 归一化。仅诊断模型追加最高分、63 个相邻差和 softmax 熵，按训练折标准化。L-BFGS-B 拟合共享斜率与递增阈值，L1 仅硬监督，L5 和 L6 加软监督。连续分数为 wᵀh。超过 δ 的累积生存概率个数就是部署档位。
- 数据集对照用其余四折原序均值计算各组上凸包，依边际收益依次提高预算。仅以折外 token 匹配 L6 成本，不用折外正确性选择策略。随机对照用组内置换的解析期望，按需与固定端点混合校正成本。L1、L5 沿各自扫描曲线按成本混合。所有混合均报告期望值。
- 按数据集分层，配对重抽问题 1,000 次取百分位区间。C 的双侧配对置换用 1,000 次独立符号翻转，加一校正，未校正多重比较。重采样固定折外预测与匹配权重。δ 扫描仅作描述，主点及门槛不随结果调整。
