# 正式 Reader 操作清单

## V6 正式原序基线

用户于 2026-12-10 冻结 `reader-en-v6`。五个数据集各 200 题，使用已验收的 TFDS Wikipedia `20230601.en/1.0.0` 和同一缓存下的 Top-64。每题的八档均取缓存的 BM25 原序前缀。主 Reader 为 Qwen2.5-14B-Instruct，vLLM 0.6.1.post1、BF16、TP=1、eager、上下文 32,768、前缀缓存关闭。请求为 tokenizer 渲染 chat template 后的整数 token ID，`temperature=0`、`top_p=1`、`n=1`、`stream=false`、`max_tokens=256`，客户端超时 90 秒。

`formal_original` 以 `(dataset, split, qid, reader, k, order_id=0)` 为键，指纹绑定 V6 正文、代码、依赖、Reader、部署启动文件、解码、评分、样本和检索缓存。读取 V6 对照 SQLite 前核对源 manifest、SQLite 与导出的文件哈希，逐条比对冻结样本和段落前缀、消息、token ID、结束原因、usage 与评分。导入的 300 条记录保留来源 run、指纹和尝试号。其余 7,700 个主观测同一观测键逐次落盘。诊断请求独立存储。

从 `kbqa/` 根目录执行。`--prepare` 在首次创建运行时使用。受保护入口先核验指定的 GPU 3 第三方 PID、共享 7B 进程与空队列、部署文件，然后打开带恢复倒计时的 14B 窗口。每次启停生成独立 `gpu-*` 运维目录。以当次核实的 PID 和计算出的窗口替换参数。

```bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="/tmp/tokenes-r-p1-deps.s6ohAo${PYTHONPATH:+:$PYTHONPATH}"
reader_python=/media/data/conda/dengxin/vllm/bin/python
run=tokenes_r/cache/formal-v6-original-002

"$reader_python" -m tokenes_r.ops.formal_original --output "$run" --prepare
bash tokenes_r/ops/prompt_compare_gpu.sh "$run" "$window_seconds" "$observed_other_gpu_pid" --formal-v6
"$reader_python" -m tokenes_r.ops.formal_original --output "$run" --report
MPLCONFIGDIR="$run/mpl-cache" /home/dengxin/miniconda3/envs/adaptiverag/bin/python \
  -m tokenes_r.ops.formal_original_plot "$run"
```

首次主批次前对 40 个固定输入跑两轮串行及并发 2、4。串行两轮、候选并发与首轮串行需逐条完整输出一致，包括答案、结束原因、评分和 token。通过且比两轮串行都快的候选中选择实测耗时最短者，其余情况用串行。`concurrency.json` 与逐条诊断保存决定依据。中断后用同一受保护入口与运行目录继续，复用已验证的并发决定和已提交的终态记录。收到响应后、SQLite 提交前中断的请求可能重发。基础设施失败可补跑，格式错误和截断按既有协议计零分。完成时复核 7B 健康、模型、引擎、缓存及分词，关闭 14B 与专用 18001 转发。

`--report` 复核 SQLite 与冻结配置、输入和评分后导出 `report.md`、`summary.json`、`quality_cost.csv` 及包含完整原始输出和答案的 `predictions.jsonl`。拒答沿用字面规则，以成功提取答案数为分母。延迟含 300 条历史请求的实测值，`summary.json` 另给新旧请求摘要。FRAMES 继续报告字符串 Acc、EM、F1，Judge 协议获批后可基于完整预测重评分。绘图入口根据已审计汇总生成五个数据集及整体的质量–实际输入 token 曲线。

## V6 正式 G0 复核与 G2 扰动生成

使用 `tokenes_r.ops.formal_perturbations`。新运行的清单独立固定排列及来源，`reader_config_id` 保留原序 V6 指纹。原序的 8,000 条逐条核对实际 chat token、段落顺序、回复和评分，并保存来源键。正式 G0 的 HotpotQA k=8 三个扰动延用同一题、同一 seed 42 和正式方案的原有顺序，直接占用 G2 A 组的对应观测槽位。14B 完成 200 题四次观测并至少翻转 20 题后，入口自动开始其余 35,400 条请求。G0 未通过时退出 3，保留逐题和汇总结果。

G2 唯一键共 44,000 个。k=0/1/2 分别以 1/1/2 条穷举输入供 A、B 共用。k≥4 以题键、k 和 seed 42 派生随机子种子，先固定原序，再不放回抽取七个非原序排列。order_id 0–3 为 A 组，4–7 为 B 组。生成按串行执行，每条立即提交 SQLite。已评分键直接续用，基础设施错误可以重试。FRAMES-dev 的字符串指标、完整原始输出和用量均随逐条记录保存。

从仓库根目录配置与原序 V6 相同的本机环境。以下路径是这轮实测环境，重跑前按实况核对。首次 CPU 准备用独立 tmux 完成，续跑保留同一运行目录。

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:/tmp/tokenes-r-p1-deps.s6ohAo${PYTHONPATH:+:$PYTHONPATH}"
reader_python=/media/data/conda/dengxin/vllm/bin/python
run=tokenes_r/cache/formal-v6-g0-g2-001

"$reader_python" -m tokenes_r.ops.formal_perturbations --output "$run" --prepare
bash tokenes_r/ops/prompt_compare_gpu.sh "$run" "$total_window_seconds" \
  "$observed_other_gpu_pid" --formal-v6-perturbations
"$reader_python" -m tokenes_r.ops.formal_perturbations --output "$run" --report
```

本轮经用户授权和空闲复核关闭了 GPU 0 上的 8002 进程，然后按原设置在 GPU 3 恢复共享 7B。受保护入口要求共享 7B 在卡 3 且队列为零，14B 继续使用卡 3、远端 8003 和本机专用 18001。保护会话监测第三方 GPU 进程、显存及期限，结束时停止经身份核验的 14B，恢复卡 3 的共享 7B，核对远端 8002 与本机 18000 的健康、模型、引擎、前缀缓存和分词，并关闭 18001。固定总窗口秒数含启停与收尾，预留 450 秒恢复。若服务位置或受保护进程变化，入口的身份检查会阻止启动。退出 4 表示主动交回 GPU 并可从 SQLite 续跑。

`input_profile.json` 汇总用实际 V6 chat token 计数及同数据集、同 k 的 7,700 条原序串行实测得到的运行时估计。生成时通过最新 `gpu-*/generate-*.log` 查看进度。SQLite 逐条提交期间的全库聚合查询可能持有读锁直至写入超时，精确总数以退出生成后的审计为准。正式 G0 的翻转与统计写入 `g0_per_question.jsonl` 和 `g0_summary.json`。GPU 清理后执行 CPU 审计，输出 `summary.json` 和含完整原始预测的 `predictions.jsonl`。

## 历史 V4 正式 G0 与 G1

用户确认冻结 TFDS Wikipedia `20230601.en/1.0.0`，直接复用 `g1-tfds-20230601.en-001` 的 Top-64。索引、召回与覆盖的验收见 [G1 TFDS 诊断](../../results/g1/G1_TFDS_DIAGNOSTIC.md)。

| 运行 | 数据及输入 | 主观测 |
| --- | --- | --- |
| `g0-formal-tfds-001` | P3 的 200 道 HotpotQA train，TFDS Top-8，原序与三个 seed 42 扰动 | 7B、14B 各 800 条 |
| `g1-reader-tfds-001` | 冻结 FRAMES-dev 200 题，TFDS Top-64 的 `{0,1,2,4,8,16,32,64}` 原序前缀 | 14B 共 1,600 条 |

两轮使用 [P3 冻结协议](../protocol/P3_PROTOCOL.md) 的 V4、两套 tokenizer 和 Reader release、关闭前缀缓存、单请求串行、90 秒超时、非流式、`temperature=0`、`top_p=1`、`n=1`、`max_tokens=256`。严格抽取唯一 `Final answer:` 末行，基于标准答案计算 Acc、EM 和 F1。格式错误及达到生成上限计零分；API、usage、结束原因和输入长度异常无评分并单列。三次连续可重试的基础设施错误暂停本 Reader。

## 数据核对与续跑

从仓库根目录执行。下列 Python 是已验证的 PowerEdge 环境。若更换环境，使用相同依赖版本，恢复时核对配置指纹。

```bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="/tmp/tokenes-r-p1-deps.s6ohAo${PYTHONPATH:+:$PYTHONPATH}"
reader_python=/media/data/conda/dengxin/vllm/bin/python
tfds=tokenes_r/cache/g1-tfds-20230601.en-001
p3=tokenes_r/cache/g0/p3-provisional-001
g0=tokenes_r/cache/g0/g0-formal-tfds-001
g1=tokenes_r/cache/g1/g1-reader-tfds-001

observe() {
  local gate=$1 run=$2
  shift 2
  "$reader_python" -m tokenes_r.ops.formal_reader "$gate" --tfds "$tfds" --p3 "$p3" --output "$run" "$@"
}

# 新建 run 才执行 --prepare。CPU 预分词并检查上下文长度。
observe g0 "$g0" --prepare
observe g1 "$g1" --prepare

# 现有共享 7B 服务。烟测用主观测键，续跑自动跳过已评分的键。
observe g0 "$g0" --resume --reader 7b --pilot 3
observe g0 "$g0" --resume --reader 7b

"$reader_python" -m tokenes_r.ops.formal_report g0 "$g0" --tfds "$tfds" --p3 "$p3"
```

`--resume` 逐键核对生成配置，仅补缺失与可重试的键。客户端在收到响应与提交 SQLite 之间中断时，该键可能重发。运行目录内的 `manifest.json`、`questions.jsonl`、`retrieval.jsonl` 和 `contexts.jsonl` 允许重建输入。每次尝试即时落盘至 `run.sqlite3`，当前各键最终结果在 `predictions.jsonl`。保留 `(dataset, split, qid, reader, k, order_id)`、实际段序、chat 输入、完整原始输出、答案与评分、token 数、状态与延迟。G1 的原序结果可按上述键直接连接后续同输入同配置的观测。

## 14B 保护窗口

沿用 [P2 A800 操作清单](P2_RUNBOOK.md) 的身份核查、空队列和 7B 恢复流程。用户批准切换共享 7B 与专用 14B，并要求保留卡 3 上第三方任务。14B 部署用通过 P3 的 NAS wrapper，保持 BF16、TP=1、eager、32,768 上下文，关闭前缀缓存。按当次窗口为 14B 与切换保护各建新的 NAS 目录和会话。A800 上的保护会话在任务结束、14B 故障或倒计时到期时立即恢复共享 7B。验证远端 8002、本机 18000 的健康、模型、缓存设置和分词，并关闭本次 18001 专用转发。

输入预检得到 G0 14B 约 112 万、G1 约 423 万实际输入 token。拟合 P3 14B 800 条的请求耗时，用本轮长度重算两项剩余请求的时长，初估活跃请求约 73 分钟。加 35% 浮动及启停、恢复预留后，计算约 110 分钟的保护时长。需按实际许可确定上限，使用短批次提前检查八档吞吐，并据实修订剩余时间。历史 P3 的窗口只适用于当时一次 800 条的运行。

同卡运行时，保护脚本验证 7B 容器进程与监听身份，并记录 NVML 中需保留的进程。7B 停止后，卡 3 只保留该已核查进程且空闲至少 74,000 MiB 才启动 14B。保护会话定期检查第三方任务显存与整体余量，触发恢复时只对身份复核通过的专用 14B 发停止信号。等卡 3 空闲至少 74,000 MiB，再按原设置恢复 7B。

本轮共存保护命令保存在忽略目录 `tokenes_r/cache/formal-reader-tfds-shared-001-ops/`，原保护脚本和日志也保留。核对 7B 验收、授权时长和需保留的 NVML PID 后，在仓库根执行。

```bash
FORMAL_GPU3_WINDOW_AUTHORIZED=yes bash \
  tokenes_r/cache/formal-reader-tfds-shared-001-ops/protected-14b.command.sh \
  "$approved_window_seconds" "$observed_other_gpu_pid"
```

脚本先做同一批正式键内的 5 题 G0 和 5 题 FRAMES 八档试跑，记录不同输入长度实测延迟，再按同一 14B 会话依次完成 G0 与 G1。恢复服务后，从 SQLite 和冻结缓存独立复核每条实际输入、引擎 token、末行提取、评分和分母。

```bash
"$reader_python" -m tokenes_r.ops.formal_report g0 "$g0" --tfds "$tfds" --p3 "$p3"
"$reader_python" -m tokenes_r.ops.formal_report g1 "$g1" --tfds "$tfds" --p3 "$p3"
# 使用带 Matplotlib 的既有 CPU 环境，且 G1 全部完成后运行。
MPLCONFIGDIR="$g1/mpl-cache" /home/dengxin/miniconda3/envs/adaptiverag/bin/python \
  -m tokenes_r.ops.formal_plot "$g1"
```

用户于 2026-12-10 持续授权在 GPU 3 上切换共享 7B 和本项目专用 14B。历史命令的授权环境变量是运行护栏，可在遵守 [AGENTS.md](../../AGENTS.md) 的持续授权及恢复条件时设置。实测每轮耗时和维护窗口仍独立记录。

V4/V5/V6 小样本对照使用 [独立入口与操作清单](../../results/prompt_comparison/PROMPT_COMPARISON.md)，采用同一组 A800 身份检查、14B 启动参数和恢复程序。V6 从冻结的 V4/V5 逐题清单及 Top-64 缓存读取输入，独立 journal 只写 V6 生成尝试。

## 统计与人工盲评

G0 各 Reader 分别报告全体、原序和扰动序 Acc、EM、F1，以题为整簇抽样，seed 42、2,000 次双侧 95% 百分位区间。翻转需有同题四次 Acc，区间为 Wilson 95%。与 2017 旧语料结果用同题、同序槽位计算配对差值区间。正式 G0 需两套 Reader 各 800 条完整观测，门槛为 14B 至少 20/200 道翻转。

G1 每档使用固定 200 题，报告平均与总实际输入 token、输出 token、Acc/EM/F1、延迟、吞吐与失败记录。对八档共用同一逐题 bootstrap 重采样，seed 42、1,000 次。报告各档质量区间与任意两档的配对差值区间；题内预算交换置换检验作为判断曲线形状的辅助。 `quality_cost.csv` 和 `quality_cost.png` 给出质量与实际输入成本。高预算是否仍有收益结合已保存的检索召回和 Reader 曲线判断。

G1 完整后，用 seed 42 冻结 100 条互异题，八档各 12 或 13 条。每档交替选自动对和自动错，优先覆盖较少出现的推理类型，抽样后重新打乱盲评条目的顺序。`calibration/sample-private.json` 保存映射，供复核人员在汇总时使用。`calibration/blinded.jsonl` 只给盲评 ID、问题、标准答案和提取出的答案。两位标注者分别填自己的空白评分表，按语义等价、数值单位、日期和多项答案完整性独立判断；第三人裁决分歧。真人评分完成后统计一致率、人工共识与自动评分混淆矩阵和典型误判。当前人工评分待完成。
