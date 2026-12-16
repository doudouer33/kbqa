# P1 与 P2 启动

## 开发与启动

从实际 `kbqa/` 根目录启动 Codex（根目录路径因服务器而异）：

```bash
cd /path/to/kbqa
codex
```

会话开始时阅读 `tokenes_r/` 的项目文档与正式方案，从 PROGRESS.md 的实际断点接续。

### P1 CPU 验证

以下从 `kbqa/` 根目录运行。本机已有 Python 3.12、`ijson` 和 `transformers`。旧 HotpotQA 评分模块需要 `ujson`，可安装到项目忽略目录。

```sh
tokenes_python=/media/data/conda/dengxin/vllm/bin/python
tokenes_deps="$PWD/tokenes_r/cache/p1-deps"
"$tokenes_python" -m pip install --target "$tokenes_deps" ujson==5.10.0
export PYTHONPATH="$tokenes_deps${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1

"$tokenes_python" -m unittest discover -s tokenes_r/tests -v
"$tokenes_python" -m tokenes_r.g0 sample \
  --train-file raw_data/hotpotqa/hotpot_train_v1.1.json --sample-size 200
```

`sample` 仅输出训练样本清单、来源哈希和采样设置。qid 排序后以 seed 42 无放回抽样。运行参数见 `python -m tokenes_r.g0 run --help`。

### P2 provisional Smoke Test 入口

在本机 CPU 环境执行。隔离 ES 使用 `http://127.0.0.1:19220`，transport 为 loopback `19320`。NAS 的默认预检要求为模型目录及适用上级路径至少 35 GiB 可用。本轮采用用户批准的限速迁移与逐文件 SHA-256 实测。ES、NAS 和 A800 GPU 3 的 Reader 切换步骤见 [P2 操作清单](P2_RUNBOOK.md)。

第一阶段前填写 `G0_ES_URL`、`G0_ES_INDEX_UUID`、`G0_14B_URL` 和两端的 release。7B release 基于实测部署，14B release 根据本机权重校验清单和启动配置预先固定。两阶段沿用 `tokenes_r/cache/p2-smoke-001-preflight/reader-releases.env` 中的值。切换需等 7B 主观测、诊断和恢复去重核对完成，并确认 7B 停机窗口。第二阶段前核实 14B 的权重清单、引擎配置和 tokenizer token IDs。7B 默认使用已有本机转发。若服务公布的模型 ID 不同，传对应的 `--model-7b` 或 `--model-14b`。

```sh
g0_smoke() {
  "$tokenes_python" -m tokenes_r.g0 run \
    --train-file raw_data/hotpotqa/hotpot_train_v1.1.json --sample-size 5 \
    --output tokenes_r/cache/g0/p2-smoke-001 \
    --es-url "${G0_ES_URL:?}" --index hotpotqa --index-uuid="${G0_ES_INDEX_UUID:?}" \
    --url-7b "${G0_7B_URL:-http://127.0.0.1:18000/v1}" --release-7b "${G0_7B_RELEASE:?}" \
    --tokenizer-7b /media/hnu/LLM/qwen2.5-7B-Instruct \
    --url-14b "${G0_14B_URL:?}" --release-14b "${G0_14B_RELEASE:?}" \
    --tokenizer-14b /media/hnu/LLM/Qwen2.5-14B-Instruct \
    --order-seed 42 --max-tokens 256 --timeout 90 --workers 1 "$@"
}
g0_smoke --only-reader 7b
# 完成 7B 验收并在获准窗口切换到 14B 后运行
g0_smoke --resume --only-reader 14b
```

如需认证，传 `--api-key-env-7b` 或 `--api-key-env-14b` 并指定保存密钥的环境变量名。密钥值不落盘。该入口需要服务支持整数 token ID 形式的 `/v1/completions`。

同一配置加 `--resume` 恢复，两个 Reader 的配置和输出目录在两个阶段保持一致。`--only-reader` 只决定本阶段发给哪个 Reader 请求，整份汇总仍包含两者的分母。已提交的成功检索和终态生成会复用，未写入的观测与 API 失败可补跑。短列表、重复段落或检索错误会保留尝试记录，恢复时重新检索相应题目。改动实验配置后使用新目录。客户端中断于服务返回与本地提交之间时，恢复可能重发该请求。

NAS 隔离重试使用 `python -m tokenes_r.ops.seed_p2_retry <原运行目录> <新运行目录> --release-14b <新 release>`，继承五题检索和二十条已验证 7B 观测，并保留来源及单独诊断。A800 使用 `ops/p2_nas_reader.py` 将该 14B 进程的临时目录、缓存和异常转储定向到私有 NAS 运行目录。该启动器关闭独立前端进程和前缀缓存，使用 `--check` 可在 GPU 屏蔽环境验证 NAS 路径。实际命令和 release 见 PROGRESS.md。

### P1 运行产物与评分候选

- `manifest.json` 和 `questions.jsonl` 保存配置、版本、源码指纹和完整问题清单。检索成功后，两个 Reader 共用 `retrieval.jsonl` 的 top-8 和 `contexts.jsonl` 的四种排列。
- `run.sqlite3` 按键逐次提交尝试记录。运行结束时导出 `predictions.jsonl` 的每键最新观测、`per_question.jsonl` 的逐题翻转和 `summary.json` 的分母、状态、质量和成本。退出码 0 表示本次所选 Reader 的观测、输入计数核对和输出 token 均齐全，2 表示缺失或异常，1 表示运行错误。整轮 P2 需在汇总中核对两个 Reader 各 20 条。输出目录在 Git 忽略范围内。
- 两个 Reader 使用相同的零样本提示和 `temperature=0`。仅对唯一的非空 `Final answer:` 末行评分，Acc 为归一化标准答案的子串匹配。格式失败、截断、超长和输入 token 计数不符均单列，候选规则下无 Acc。翻转率以具有四次有效 Acc 的题为分母。
- 延迟为客户端逐请求往返时间。请求吞吐量按历次请求活跃时段的并集计算。缓存 token 和引擎 usage 缺失时保留空值。P2 核实后再冻结候选配置。
