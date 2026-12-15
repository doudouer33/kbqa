# V6 候选语义评分

仅处理 `formal-v6-g0-g2-001` 已验收的五组 Reader 预测。评分独立于正式指标及 G2 标签。新评分按观测键连接，禁止用去重后的请求数作 Acc 的分母。

## 输入和评分

1. [数据准备](ops/judge_inputs.py) 中的 SYSTEM 为用户给定英文全文。用户消息为只有 Question、Reference answer(s)、Predicted answer 三个键的 JSON。保留问题和答案全部原文、参考列表顺序与重复项。按完整消息 SHA-256 索引并检查相等性。所有 k、顺序、Reader 上下文、推理与旧分只在本机源数据及分析中使用。
2. 复核 V6 提取与原有三个分数。格式错误、到限沿用旧协议零分，无 Judge ID。对其余请求，14B 的 tokenizer 套用 chat template，含生成标记，按整数 ID 请求同一个 14B。检查引擎模型、长度和每条 usage。
3. 使用用户指定生成参数。无约束测试出现追加解释，最终全批统一限定 `guided_choice=["TRUE","FALSE"]`。只接受 stop 且去首尾空白后完全等于 TRUE 或 FALSE 的输出。其他情况单列并补跑，未齐时禁止汇总。
4. 先选每组闭卷原评分各一条试跑，再用独立的 160 条请求复测并发。诊断每组每档原始 0 和 1 各两条，固定按请求哈希升序取未使用项，先取一遍各一条再重复一次。试跑避开诊断样本。两轮串行必须一致，其余档都与首轮逐条比较。全量主批次重新请求，诊断不混入主结果。

## 启动与恢复

从仓库根运行。已验收目录无需再次准备。新建时指定全新输出路径。完整输入清单和配置绑定，运行库另绑定 [执行器](ops/judge_run.py) 及 [HTTP 客户端](ops/judge_worker.py) 源码哈希。

```bash
umask 077
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD:$PWD/tokenes_r/cache/p1-deps${PYTHONPATH:+:$PYTHONPATH}"
py=/media/data/conda/dengxin/vllm/bin/python
src=tokenes_r/cache/formal-v6-g0-g2-001
out=tokenes_r/cache/v6-judge-14b-002
# 首次准备时改用未占用的 out
"$py" -m tokenes_r.ops.judge_inputs "$src" "$out"
"$py" -m tokenes_r.ops.judge_run --output "$out"
"$py" -m tokenes_r.ops.judge_audit "$out"
```

只在 [GPU 3 授权与身份、空队列、显存核验](FORMAL_READER_RUNBOOK.md#14b-保护窗口) 满足时启动。按当次检查填写第三方 NVML PID 和总窗口秒数（本次 5,400，含恢复预留 450 秒）。正式主批次启动前，诊断根据实测速度写出时间估计。使用本地持久 HTTP 客户端，经 SSH 专用转发 18001 → 8003 每次送入一条请求，逐条提交到本机 SQLite。远端独立保护会话到期或异常时恢复 7B。结束后核对 gpu-* 目录中的恢复状态、服务身份和两端端口。不要在写入期间进行全库统计。

```bash
bash tokenes_r/ops/prompt_compare_gpu.sh "$out" "${WINDOW_SECONDS:?}" "${OTHER_PID:?}" --judge-v6
```

同一入口按键恢复，只重发未获合法主判定或中断时尚未提交的请求。一次批次最多累积 10 次异常，退出 2 自动重试，最多运行三次。退出 4 表示交回 GPU 的截止时间已到。检查日志后根据重新核验的资源条件续跑。首轮并发诊断未完成时重做诊断，完成后复用冻结决定。

## CPU 复核和产物

```bash
"$py" -m tokenes_r.ops.judge_audit "$out"
"$py" -m tokenes_r.ops.judge_report "$out"
MPLCONFIGDIR="$out/mpl-cache" /home/dengxin/miniconda3/envs/adaptiverag/bin/python \
    -m tokenes_r.ops.judge_plot "$out"
"$py" -m unittest discover -s tokenes_r/tests
```

- `manifest.json`、`input_profile.json` 和 `requests.jsonl` 保存输入配置、去重前后分布与实际请求。前置无约束诊断另存 `v6-judge-14b-001`，不复用其分数。
- `mapping.jsonl` 保留全部原键、原分与 judge_id。`judge.sqlite3` 保存实际判定和诊断尝试。`smoke.json`、`concurrency.json` 记录诊断和估时。
- `judge_scores.jsonl` 每个唯一请求一条，带原始响应。`observations.jsonl` 按 44,000 个键回填语义分。`errors.jsonl` 独立保存异常。`source_audit.json`、`audit.json` 提供检查与计数。
- `V6_JUDGE_METRICS.csv` 按数据集、范围和预算保存小数比例，all_orders 表示全部已验收顺序，bm25 只取原序。k 为 all 的行汇总该范围。无扰动时翻转率留空。完整分歧案例在 `examples.md` 和 `examples.jsonl`。
- `sample_manifest.jsonl` 是私有抽样清单，含原键和自动判定。只把 `reviewer_a.jsonl` 和 `reviewer_b.jsonl` 的副本分别交给两名独立评审。按给定问题、参考答案和提取答案判断别名、数值单位、日期与多项完整性，填 human_score 为 1 或 0，必要时填 notes。分歧由第三人独立裁决，使用 `adjudication.jsonl` 的副本。原表保持空白。评审者不接触清单、案例或自动结果。评分与裁决未完成前不报告人工一致率。
