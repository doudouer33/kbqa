# HotpotQA BERT F1 回归与 ε 动态 Top-K

BERT 读取原始 question，预测 `k = 0, 1, 2, 3, 10` 对应的五个 Answer F1。所有回答、EM 和检索成本均复用父实验已核验的逐题记录。Train、Validation、Test 沿用冻结的 4,000 / 500 / 500 QID。此前分类实验已使用这 500 道 Test 题，本实验复用它们做同划分比较。Test 的用途限定为评估冻结后的策略。正式论文结论需要新的独立测试集确认。

## 训练与冻结规则

训练覆盖全部 4,000 道题，其中 1,036 道题的五个候选 F1 均为 0。线性输出头产生五个独立 logits，训练用 `BCEWithLogitsLoss` 对连续 F1 取均值，推理逐个应用 sigmoid。模型唯一文本输入为 question，监督直接来自逐 k F1。分类标签、类别权重、题型元数据和证据召回均在训练目标之外。

| 设置 | 实际值 |
| --- | --- |
| Backbone 与 tokenizer | `bert-base-uncased`，快照 `86b5e0934494bd15c9632b12f734a8a67f723594` |
| 优化器、学习率、权重衰减 | AdamW，2e-5，0.01 |
| Batch、最大序列长度、Epoch、seed | 32，128，3，42 |
| 调度与梯度裁剪 | 375 步线性调度，warmup 比例 0.1（37 步），梯度范数上限 1.0 |
| 设备与精度 | RTX 4090，FP16 autocast，初始损失缩放 1,024，动态 padding 到 8 的倍数 |
| 环境 | PyTorch 1.13.1+cu117，Transformers 4.26.0.dev0，本地模型缓存 |

| Epoch | Train BCE | Validation BCE |
| ---: | ---: | ---: |
| 1 | 0.648926 | 0.611055 |
| 2 | 0.583162 | 0.601350 |
| **3** | **0.544687** | **0.597664** |

Checkpoint 按最低 Validation BCE 选，平局取最早 Epoch。Epoch 3 的 Validation 预测直接复用训练时缓存。每题选满足 `pred_F1(k) >= max(pred_F1) - ε` 的最小数值 k，ε 表示预测 F1 容忍差距。全部 31 个 ε 使用同一组预测。Score 为平均 F1 减去 `0.1 × 平均 Context Tokens / 1000`。Validation 依次按最高 Score、最高 F1、最低 Tokens、最小 ε 选出 ε=0.05。Type-aware Rule Baseline 使用 HotpotQA 的真实 type 元数据，遍历 25 对 k，经相同的 Score、F1 和成本规则选出 bridge=3、comparison=2。完全平局时按 `(k_bridge, k_comparison)` 升序。Test 入口校验冻结 Checkpoint、Validation 策略、预测清单和评估协议，仅执行已经选定的 ε 和题型组合。 [实际训练配置](runs/training/plan.json) · [Smoke](runs/training/smoke.json) · [完整训练历史](runs/training/history.json) · [损失曲线](runs/training/figures/training_validation_bce.png) · [Checkpoint](runs/training/frozen_checkpoint.json) · [冻结策略与协议](runs/validation/selected_policy.json)

## 策略结果

![Validation F1–Context Tokens](runs/validation/figures/f1_vs_context_tokens.png)

同预算 ΔF1 为实际 F1 减去相同平均 Context Tokens 下的固定策略插值 F1。每个集合独立构建相邻固定 k 连线和固定策略上凸包，成本超出覆盖范围时留空。本次五个固定点在两套数据上都落在各自上凸包上，因此两种 ΔF1 数值相同。Oracle-Candidate 逐题选择真实 F1 最大的候选，平局优先真实 Tokens 更少、再选更小 k，是使用真实指标的诊断点。

| 方法 | Val F1 | Val EM | Val Tokens | Val Score | Test F1 | Test EM | Test Tokens | Test Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed k=0 | 0.31515 | 0.254 | 0.00 | 0.31515 | 0.31414 | 0.240 | 0.00 | 0.31414 |
| Fixed k=1 | 0.49785 | 0.414 | 94.77 | 0.48837 | 0.49312 | 0.408 | 95.33 | 0.48359 |
| Fixed k=2 | 0.52765 | 0.448 | 177.82 | 0.50986 | 0.52195 | 0.430 | 182.47 | 0.50371 |
| Fixed k=3 | 0.53522 | 0.460 | 260.00 | 0.50922 | 0.52869 | 0.442 | 266.54 | 0.50203 |
| Fixed k=10 | 0.54541 | 0.470 | 799.79 | 0.46543 | 0.54604 | 0.452 | 812.44 | 0.46480 |
| **BERT F1 Regression，ε=0.05** | **0.53122** | **0.448** | **232.19** | **0.50800** | **0.51324** | **0.424** | **243.00** | **0.48894** |
| Type-aware Rule Baseline | 0.53652 | 0.460 | 243.98 | 0.51213 | 0.53130 | 0.444 | 249.81 | 0.50632 |
| Matched-distribution Shuffle 均值 | 0.51766 | 0.437 | 226.22 | 0.49504 | 0.51352 | 0.425 | 235.41 | 0.48998 |
| Hierarchical-CE | 0.39767 | 0.328 | 54.84 | 0.39219 | 0.37361 | 0.284 | 48.80 | 0.36873 |
| Hierarchical-WCE | 0.50222 | 0.426 | 152.32 | 0.48699 | 0.45340 | 0.370 | 160.64 | 0.43733 |
| Flat5-CE | 0.41095 | 0.342 | 43.40 | 0.40661 | 0.37820 | 0.296 | 39.47 | 0.37426 |
| Flat5-WCE | 0.50246 | 0.428 | 222.57 | 0.48021 | 0.44560 | 0.358 | 225.04 | 0.42310 |
| Oracle-Candidate | 0.67639 | 0.578 | 87.23 | 0.66767 | 0.67513 | 0.574 | 114.38 | 0.66370 |

[Validation 完整对照](runs/validation/results.csv) · [31 个 ε](runs/validation/epsilon_sweep.csv) · [25 个题型组合与 Pareto 标记](runs/validation/type_rule_sweep.csv) · [ε 诊断图](runs/validation/figures/epsilon_diagnostics.png) · [Test 完整对照](runs/test/results.csv) · [Test F1–Context Tokens 图](runs/test/figures/f1_vs_context_tokens.png)

- 回归策略在两个集合的 F1 和 Score 均超过四个历史硬标签方案。相对历史 Score 最强的 Hierarchical-WCE，Validation 和 Test Score 分别增加 0.02101 和 0.05161，同时使用更多上下文。历史模型的训练轮数和 Checkpoint 选择规则也不同，这次比较衡量整套方案的表现。
- BERT 的冻结策略在 Validation 的 232.19 Tokens 预算下，ΔF1 为 −0.00144，在 Test 的 243.00 Tokens 预算下为 −0.01356。Validation 有 20 个 ε 的 ΔF1 为正，其中 ε=0.21 的 ΔF1 最大（+0.03499、45.61 Tokens），其 Score 为 0.43350。这个预算区间的优势来自 Validation 扫描。
- 题型规则用真实元数据，在 Validation 和 Test 的 ΔF1 分别为 +0.00278 和 +0.00396，且两套数据的 Score 均高于冻结的 BERT 和所有固定 k。Test 上规则比 BERT 多用 6.81 Tokens，F1 高 0.01806，Score 高 0.01738。
- ε 从 0 升到 0.30 时，Validation 的平均 Tokens 从 529.24 降至 25.58，k=10 占比从 54.0% 降至 0%，k=0 占比从 0% 升至 73.4%。在 ε=0.05，按 k=0/1/2/3/10 排序的计数为 Validation `0/208/195/35/62`、Test `0/200/213/20/67`。

## 回归诊断

Validation 整体 MAE 为 0.36147，RMSE 为 0.42252。Test 分别为 0.34491 和 0.40554。标准差使用当前集合的总体标准差。

| k | Val MAE | Val RMSE | Val 真实均值 / 预测均值 | Val 真实 SD / 预测 SD | Val Pearson / Spearman | Test Pearson / Spearman |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.3156 | 0.3943 | 0.3151 / 0.3087 | 0.4380 / 0.2305 | 0.4437 / 0.4255 | 0.4594 / 0.4511 |
| 1 | 0.3912 | 0.4433 | 0.4979 / 0.4747 | 0.4699 / 0.2129 | 0.3510 / 0.3654 | 0.4891 / 0.4806 |
| 2 | 0.3712 | 0.4259 | 0.5276 / 0.5001 | 0.4701 / 0.2349 | 0.4325 / 0.4486 | 0.4810 / 0.4760 |
| 3 | 0.3662 | 0.4253 | 0.5352 / 0.5093 | 0.4712 / 0.2413 | 0.4399 / 0.4443 | 0.4858 / 0.4842 |
| 10 | 0.3632 | 0.4224 | 0.5454 / 0.5274 | 0.4704 / 0.2429 | 0.4473 / 0.4643 | 0.4382 / 0.4469 |

| 相对 k=0 的增益 | Validation Pearson / Spearman | Test Pearson / Spearman |
| ---: | ---: | ---: |
| k=1 | 0.1888 / 0.1782 | 0.1087 / 0.1080 |
| k=2 | 0.1043 / 0.1265 | 0.0810 / 0.1088 |
| k=3 | 0.1377 / 0.1627 | 0.1168 / 0.1397 |
| k=10 | 0.1319 / 0.1526 | 0.1241 / 0.1401 |

两个集合均有 500 条不同的预测 F1 曲线。逐 k 的预测标准差约为真实标准差的 45%–55%，验证了预测向均值集中。Validation 的逐题预测曲线跨度中位数为 0.1955，真实曲线为 0.3333。模型为全部 Validation 题、以及 Test 除一道题的 k=1 外的各个正 k，均预测相对 k=0 的正收益。增益相关性弱于 F1 水平相关性，这与 Shuffle 诊断中的 Test 结果一致。两套数据的相关系数均可定义。 [Validation 回归统计](runs/validation/regression_metrics.json) · [Test 回归统计](runs/test/regression_metrics.json) · [逐 k 对比及逐题曲线](runs/validation/figures/predicted_vs_true_f1.png)

## Matched-distribution Shuffle

每个集合使用 seed 42 和 NumPy PCG64 独立生成 1,000 个置换。每次保持模型的 k 计数，并按置换后的逐题动作重新查 F1、EM、Tokens 和证据召回。区间为置换结果的 2.5% 和 97.5% 经验分位数，标准差使用样本标准差。

| 指标 | Validation 均值 ± SD [95% 区间] | Test 均值 ± SD [95% 区间] |
| --- | --- | --- |
| Answer F1 | 0.51766 ± 0.00886 [0.50040, 0.53522] | 0.51352 ± 0.00866 [0.49641, 0.52954] |
| EM | 0.43704 ± 0.00917 [0.418, 0.454] | 0.42454 ± 0.00881 [0.408, 0.440] |
| Context Tokens | 226.22 ± 2.78 [221.10, 231.62] | 235.41 ± 3.00 [229.75, 241.35] |
| F1-Cost Score | 0.49504 ± 0.00886 [0.47783, 0.51277] | 0.48998 ± 0.00864 [0.47289, 0.50593] |

Validation 实际策略相对 Shuffle 均值的 F1、Tokens、Score 差为 +0.01355、+5.97、+0.01296，实际 Score 位于第 92.2 百分位（经验上尾概率 0.0789）。Test 差为 −0.00028、+7.59、−0.00104，实际 Score 位于第 42.9 百分位（0.5714）。Validation 的逐题分配收益在冻结 Test 策略上未复现。 [Validation Shuffle](runs/validation/shuffle_metrics.json) · [Validation 对比图](runs/validation/figures/shuffle_comparison.png) · [Test Shuffle](runs/test/shuffle_metrics.json) · [Test 对比图](runs/test/figures/shuffle_comparison.png)

## Sentence Evidence Recall Lower Bound

沿用 Scheme D 的句级字面匹配下界。历史曲线来自已验证进入最终 Prompt 的 Reader 文本。脚本核对两次实验的正式上下文、预测和完成文件摘要，并逐题核对 F1、EM、Tokens 和预测文本。k=0 在存在有效 Gold Evidence 时根据已核验的空检索上下文记为 0。无法校验的题目记为缺失，均值以有效题为分母。匹配不确定的句子沿用 Scheme D 口径，保留原分母且不给命中。证据指标仅供诊断。

| 策略 | Validation | Test |
| --- | ---: | ---: |
| Fixed k=0 | 0.0000 | 0.0000 |
| Fixed k=1 | 0.3702 | 0.3519 |
| Fixed k=2 | 0.4824 | 0.4761 |
| Fixed k=3 | 0.5304 | 0.5271 |
| Fixed k=10 | 0.6125 | 0.6372 |
| BERT ε=0.05 | 0.4861 | 0.4733 |
| Type-aware Rule Baseline | 0.5134 | 0.5078 |
| Matched-distribution Shuffle 均值 | 0.4555 | 0.4502 |
| Oracle-Candidate | 0.2409 | 0.2584 |

以上策略在每个集合均有 500 道有效题，所有 31 个 Validation ε 和每次 Shuffle 置换也有完整覆盖。Oracle 按 Answer F1 选 k，平局取成本更低的动作。其中 54.4%–56.8% 的题选 k=0，解释了较低的证据召回。 [Validation 证据覆盖与来源](runs/validation/evidence_coverage.json) · [Test 证据覆盖与来源](runs/test/evidence_coverage.json)

## 复现

从仓库根目录执行，使用已有的本地 BERT 缓存、父实验逐题指标、校验报告与划分文件。证据诊断读取 `../hotpotqa_train_5000_bert/data/curves.jsonl` 和同目录的 `metadata.json`，缺少这些历史产物时报告缺失并继续主体评估。

```sh
PYTHON=/home/dengxin/miniconda3/envs/adaptiverag/bin/python
REGRESSION=experiments/hotpotqa_hierarchical_topk/f1_regression
"$PYTHON" -B "$REGRESSION/scripts/train.py" --smoke
"$PYTHON" -B "$REGRESSION/scripts/train.py"
"$PYTHON" -B "$REGRESSION/scripts/predict.py" --split val
"$PYTHON" -B "$REGRESSION/scripts/evaluate.py" --split val
"$PYTHON" -B "$REGRESSION/scripts/predict.py" --split test
"$PYTHON" -B "$REGRESSION/scripts/evaluate.py" --split test
```

`train.py` 首次运行会自动做 Smoke，成功后训练，并支持从最后一个完整 Epoch 恢复。已有 Checkpoint 时复用本地产物。冻结清单校验数据与模型的 SHA-256。代码、配置、轻量结果和 PNG 属于实验记录，模型权重和逐题预测在 Git 忽略规则内。
