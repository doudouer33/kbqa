# V6 候选语义评分

仅处理 `formal-v6-g0-g2-001` 已验收的五组 Reader 预测。评分独立于正式指标及 G2 标签。新评分按观测键连接，禁止用去重后的请求数作 Acc 的分母。

## 输入和评分

1. [数据准备](../../ops/judge_inputs.py) 中的 SYSTEM 为用户给定英文全文。用户消息为只有 Question、Reference answer(s)、Predicted answer 三个键的 JSON。保留问题和答案全部原文、参考列表顺序与重复项。按完整消息 SHA-256 索引并检查相等性。所有 k、顺序、Reader 上下文、推理与旧分只在本机源数据及分析中使用。
2. 复核 V6 提取与原有三个分数。格式错误、到限沿用旧协议零分，无 Judge ID。对其余请求，14B 的 tokenizer 套用 chat template，含生成标记，按整数 ID 请求同一个 14B。检查引擎模型、长度和每条 usage。
3. 使用用户指定生成参数。无约束测试出现追加解释，最终全批统一限定 `guided_choice=["TRUE","FALSE"]`。只接受 stop 且去首尾空白后完全等于 TRUE 或 FALSE 的输出。其他情况单列并补跑，未齐时禁止汇总。
4. 先选每组闭卷原评分各一条试跑，再用独立的 160 条请求复测并发。诊断每组每档原始 0 和 1 各两条，固定按请求哈希升序取未使用项，先取一遍各一条再重复一次。试跑避开诊断样本。两轮串行必须一致，其余档都与首轮逐条比较。全量主批次重新请求，诊断不混入主结果。

## 启动与恢复

从仓库根运行。已验收目录无需再次准备。新建时指定全新输出路径。完整输入清单和配置绑定，运行库另绑定 [执行器](../../ops/judge_run.py)、[远端入口](../../ops/judge_remote.py) 及 [HTTP 客户端](../../ops/judge_worker.py) 源码哈希。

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

002 为跨机测试目录。历史入口为 bash tokenes_r/ops/prompt_compare_gpu.sh "$out" "$WINDOW_SECONDS" "$OTHER_PID" --judge-v6，通过本机 18001 专用转发访问 8003。002 在并发测试中断开，没有主评分。

### A800 私有目录执行

用户授权将 003 的分词结果、校验标识、参数和执行代码放入 A800 项目私有 NAS 目录并取回结果。复用 002 已核验请求。复现时以本次已通过的 14B 服务验证 JSON 作为 VERIFY_JSON（只取合成分词探针），使用新目录。

```bash
prev="$out"
out=tokenes_r/cache/v6-judge-14b-003
"$py" -m tokenes_r.ops.judge_pack "$prev" "$out" "${VERIFY_JSON:?}"
"$py" -m tokenes_r.ops.judge_audit "$out"
ops=tokenes_r/cache/formal-reader-tfds-shared-001-ops
mkdir "$out/bundle"
cp "$out/work.zlib" tokenes_r/ops/judge_{run,worker,remote}.py tokenes_r/ops/judge_window.sh \
  "$ops/p2_nas_reader.py" "$ops/start-14b-nas.command.sh" "$ops/switch-gpu3.command.sh" "$out/bundle/"
(cd "$out/bundle" && sha256sum * > checksums && tar cf ../bundle.tar .)
```

传输前按源 manifest 核对两个 14B 部署文件和 18 项权重校验结果。只向新建的 A800 私有目录（权限 0700）传输 bundle.tar，断点续传可用 rsync --append-verify。核对整个 tar 的 SHA-256 后解包，运行 sha256sum -c checksums、python3 -B judge_remote.py 核对执行指纹和输入数。实际数据不含检索、推理、顺序、预算或旧评分。分词 ID 可还原三字段内容，按原数据保护。

只在 [GPU 3 授权与身份、空队列、显存核验](FORMAL_READER_RUNBOOK.md#14b-保护窗口) 满足时启动。先在本机用原 verify-reader.py 复核共享 7B，确认 A800 8003 和本机 18001 空闲。在远端私有目录内的独立 tmux 会话执行下列命令，OTHER_PID 是当次核验的第三方 NVML PID，窗口总秒数含恢复预留 450 秒。

```bash
bash judge_window.sh 5400 "${OTHER_PID:?}"
```

[远端窗口](../../ops/judge_window.sh) 启动独立保护会话，CPU 客户端逐条请求回环 8003，响应逐条提交 NAS SQLite。主批次前写出诊断和估时。只通过 latest 指向的 window.log 观察进度，不在写入期间统计整库。结束后取回同目录的 exit.status、7b-restore.status、recovery.log，以及运行根目录的 judge.sqlite3、smoke.json、concurrency.json 和 service-*.json，校验哈希并复查远端和本机共享服务。003 无需建立专用转发。

同一入口按键恢复，只重发未获合法主判定或中断时尚未提交的请求。一次批次最多累积 10 次异常，退出 2 自动重试，最多运行三次。退出 4 表示交回 GPU 的截止时间已到。检查日志后根据重新核验的资源条件续跑。首轮并发诊断未完成时重做诊断，完成后复用冻结决定。

## CPU 复核和产物

```bash
"$py" -m tokenes_r.ops.judge_audit "$out"
"$py" -m tokenes_r.ops.judge_report "$out"
MPLCONFIGDIR="$out/mpl-cache" /home/dengxin/miniconda3/envs/adaptiverag/bin/python \
    -m tokenes_r.ops.judge_plot "$out"
"$py" -m unittest discover -s tokenes_r/tests
```

- `manifest.json`、`input_profile.json` 和 `requests.jsonl` 保存输入配置、去重前后分布与实际请求。前置无约束诊断与跨机故障记录分别存于 `v6-judge-14b-001`、`v6-judge-14b-002`，均不复用其分数。
- `mapping.jsonl` 保留全部原键、原分与 judge_id。`judge.sqlite3` 保存实际判定和诊断尝试。`smoke.json`、`concurrency.json` 记录诊断和估时。
- `judge_scores.jsonl` 每个唯一请求一条，带原始响应。`observations.jsonl` 按 44,000 个键回填语义分。`errors.jsonl` 独立保存异常。`source_audit.json`、`audit.json` 提供检查与计数。
- `results/judge/V6_JUDGE_METRICS.csv` 按数据集、范围和预算保存小数比例，all_orders 表示全部已验收顺序，bm25 只取原序。k 为 all 的行汇总该范围。无扰动时翻转率留空。完整分歧案例在 `examples.md` 和 `examples.jsonl`。
- `sample_manifest.jsonl` 是私有抽样清单，含原键和自动判定。只把 `reviewer_a.jsonl` 和 `reviewer_b.jsonl` 的副本分别交给两名独立评审。按给定问题、参考答案和提取答案判断别名、数值单位、日期与多项完整性，填 human_score 为 1 或 0，必要时填 notes。分歧由第三人独立裁决，使用 `adjudication.jsonl` 的副本。原表保持空白。评审者不接触清单、案例或自动结果。评分与裁决未完成前不报告人工一致率。
