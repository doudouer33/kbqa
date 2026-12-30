# 当前交接 · 2026-12-16

[完整历史至 12 月 15 日](docs/history/PROGRESS.md) · [迁移清单](docs/history/MIGRATION.md)

TFDS Top-64、G1 与 V6 G0（21/200 翻转）已验收。五组各 200 题，原序 8,000 条，含扰动共 44,000 条，13 条格式错误与 33 条截断沿用零分。Reader 运行位于 cache/formal-v6-g0-g2-001，候选 J1 位于 cache/v6-judge-14b-003。共享 7B 已恢复。

J1 有拒答获 TRUE 的情况。[500 题盲评](docs/runbooks/JUDGE_RUNBOOK.md)及 FRAMES-dev 100 题人工校准待完成。保留 String Acc 正式协议。G2 试点已完成，禁止自动扩大规模。

目录整理后从仓库根按[启动说明](docs/runbooks/START.md)设置环境并运行单测。

验收通过。vllm Python 下 unittest discover 的原 36 项及新增 test_docs 路径检查通过。git show d8d3bbd 与迁移后两份 CSV、三张 PNG 逐字节一致，v2 仅更新一处链接。sha256sum -c 核验 V6 predictions.jsonl、Reader run.sqlite3 和 J1 judge.sqlite3，迁移前后均相同。自动审批拒绝直接推送默认分支，保留本地提交。

G2 参数及判定见 PLAN。PowerEdge CPU 已完成本地冻结编码及两套实验，工作目录 cache/g2-1216。A800 不参与。

## G2 交接

[报告](results/g2/REPORT.md) · [操作与复算](docs/runbooks/G2_RUNBOOK.md)。J1 与 String 的 G2-A 增益为 +3.2、+1.4 个百分点。G2-B 的 L6 相关为 0.0232、−0.0063，均低于 L1。G2-C 主点比数据集级低 4.75、2.22 个百分点。两套 A/B/C 均未通过，停止扩量。后续需完成人工校准并讨论标签集中、可学习性和部署目标，未经确认不变更协议。

按 runbook 执行 encode、train、report、plot，全部成功。cache/g2-1216 下 run1 与 replay 使用相同 features.npz，两评分各 22 个数组完全相同。独立读取 44,000 条 observations.jsonl 复算单次与稳健硬标签、原序 Acc 和 token，复核五折一致及所有 Spearman 点估计，均通过。Reader 预测及两份 SQLite 再验 SHA-256 无变化。旧 vllm 环境 38 项通过、3 项缺 SciPy 跳过，DrKnow_base 的 4 项 G2 测试全通过，覆盖上述 3 项。下一条只读复核命令（仓库根目录）如下。

```sh
/media/data/conda/dengxin/DrKnow_base/bin/python -m unittest discover -s tokenes_r/tests -p test_g2.py
```

## Learning curve
DrKnow_base，CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1，python -m tokenes_r.experiments.learning_curve.check 复核 manifest、标签及 N=800，L1 0.0170567334、L6 −0.0063095706，逐题分数最大差 0。独立目录 cache/learning_curve-2000，下一步在 G1 环境执行 python -m tokenes_r.experiments.learning_curve.prepare。

### 2026-12-19 CPU 阶段（PowerEdge 本机时间）
- G1 train 源哈希一致，seed 42 排除旧键与规范化题文。初抽 MuSiQue 2hop__136683_80243 的别名 $ 在冻结评分下为空，首次索引校验中断于检索前。保留 precheck，按相同 RNG 从剩余合法题补一题，正式清单见 cache/learning_curve-2000/samples.json。
- G1 环境 python -m tokenes_r.experiments.learning_curve.prepare 通过索引校验，正在逐题检索。DrKnow_base 执行 routing.encode，新增向量 1000×1024，权重文件指纹相同。原池 train、metrics 已完成 570 个独立拟合，五折 N=800 逐题复现。G2、learning_curve、formal 系列 4+4+11 个测试通过，bash -n 通过。V6 原并发 2/4 未通过完整输出一致性，沿用串行。
- 本机 18000 起初无监听，tmux lc-7b 重建 SSH 转发，7B 核验通过。实测卡 3 有两个第三方进程，扩展旧保护脚本为 PID 集合，每个 ≤4096 MiB，合计 ≤6800 MiB，保留 74000/26000 MiB 门槛。未切换。下一步用 Reader 环境 python -m tokenes_r.experiments.learning_curve.reader --prepare 核对 24000 输入。

### 05:04 启动前
Pyserini 1.2.0 正式索引全部文件校验完成，1,000 个检索键各一次。A 组 24,000 键及排列独立核验通过，V6 输入长度预检进行中。原池 metrics、intervals 和 plot 退出正常，七组临时图表限于旧题。见 docs/runbooks/LEARNING_CURVE.md。默认 main 提交并推送被自动审批拒绝，未写远端。

### 05:06 GPU 3
CPU 预检 81,916,063 token，最长 16,794。窗口 1 由 tmux lc-reader 启动，日志 cache/learning_curve-2000/window1.log，远端 21:05:38 UTC 启动恢复保护，切换时第三方占用 3343 + 2835 MiB。14B 启动后余量 29489 MiB，8003 和本机 18001 已核对。首条实际响应模型和用量一致，真实生成进行中。查看进度 tail -3 tokenes_r/cache/learning_curve-2000/reader/gpu-*/generate-*.log。恢复后按 docs/runbooks/LEARNING_CURVE.md 审计。

### 05:22 后台交接
用户确认正常运行后可结束会话。真实首批 96/96 正常，四组各 24 条均为 14B，token 核验通过。400 条日志 0.4324 req/s，预计剩余约 15.16 小时。GPU 3 最近核验空闲 26005 MiB，接近 26000 保护阈值，保留自动恢复。tmux lc-reader 持续运行，lc-7b 为共享转发，lc-finish 等待 window1.exit 为 0 且恢复核验通过后执行 finish.sh（含报告）。若非零，先核实恢复，再按运行手册续跑，未完成时不得宣称全量曲线完成。最终结果与恢复尚未实测。查看 tail -4 tokenes_r/cache/learning_curve-2000/reader/gpu-*/generate-*.log 以及 window1.exit、finish.log 和 finish.exit。

### 2026-12-19 18:54 CST 状态复查
05:33:25 GPU 3 空闲约 25413 MiB，触发 26000 MiB 保护。14B 退出超过原等待窗口，7b-restore.status 为 recovery_failed。窗口和后处理均退出 1。SQLite 成功 668/24000（27 题完整，另 1 题 20 条），3 个 API 错误待补。18:52 复查发现 8002/8003 均无服务，已实时核对卡 3 身份、两第三方占用、余量 75064 MiB 和远端脚本 SHA，使用原 restore_7b 函数恢复。18:53 远端 8002 恢复，本机 18000 verify-reader.py 7b 退出 0，见 cache/learning_curve-2000/7b-recovered.json。第三方仍在，18001 已关。暂停续跑，先处理保护脚本退出等待过短及同卡余量问题。不要沿用第一窗口的 PID 或自动重启。

### 2026-12-19 19:23 CST 第二窗口
用户要求现在续跑。核实 668 个成功键、Reader 代码哈希不变，4 项曲线单测、保护脚本语法和三种显存进程模拟检查通过。14B 停止等待延长至 300 秒，总恢复预留 900 秒。运行时最低空闲 24000 MiB 且空闲加 Reader 占用至少 74000 MiB，保留两第三方进程限制和实际启停前的 74000 MiB 检查。共享三队列为零后 tmux lc-reader2 启动 72000 秒窗口。远端保护开始 11:23:20 UTC，日志 cache/learning_curve-2000/window2.log。成功恢复后同一 tmux 继续 finish.sh。检查 tail -4 tokenes_r/cache/learning_curve-2000/reader/gpu-20261219T112308Z/generate-*.log 和 window2.exit、finish2.exit。

### 2026-12-19 22:36 CST 第三窗口
第二窗口在 21:34 因第三方 PID 变化触发恢复，7B 已恢复。用户授权放宽共享检测并继续。第三窗口按实时显存统计，第三方可以换 PID、进入或退出，合计上限 6800 MiB。监控固定本轮大额 NVML 分配作显存核算，发信号仍只依据原 tmux、容器进程和监听身份复核。保留 24000 MiB 空闲和 74000 MiB 恢复检查，加载期间最多 180 秒识别大额分配。客户端可重试错误后健康探测失败时，尝试重连本窗口专用隧道并重新验证身份。连接故障分支尚未实机触发。四项测试通过，包含模拟上次 PID 变化及余量不足。实际启动前两第三方进程 2835+3169 MiB，空队列，22:36:23 保护开始。tmux lc-reader3，查看 tail -4 tokenes_r/cache/learning_curve-2000/reader/gpu-20261219T143612Z/generate-*.log，另见 window3.log、window3.exit、finish3.log、finish3.exit。仅在窗口成功恢复后自动运行 finish.sh。

### 2026-12-20 16:31 CST
第三窗口生成日志于 10:18 到达 24000，窗口收尾 SSH 超时，退出 1，原后处理未启动。16:29 检查远端 14B 空队列，确认本窗口身份后触发原远端 cleanup.request，16:30:10 开始恢复。已验证远端 8002 和本机 18000 的共享 7B、分词、版本和禁用前缀缓存，18001 关闭。初次空状态留在 initial-restore.status，真实恢复证据在同一 gpu-20261219T143612Z 目录的 second-restore.log、remote-restore.status 和 7b-restored-service.json。16:31:13 通过 tmux lc-finish3 补启动 finish.sh。查看 tail -10 tokenes_r/cache/learning_curve-2000/finish3.log 及 finish3.exit，完整审计与训练尚待完成。

### 2026-12-20 16:58 CST 完成
finish3.exit 为 0，16:41 已生成最终报告与七组 PNG、PDF。24,000 终态中 23,991 正常、9 截断，6 次 API 错误已补齐。五组 pooled OOF 800→1800，L1 0.0171→0.0507、L6 −0.0063→0.0097，两项配对增量区间均含零。结果见 results/learning_curve/REPORT.md。pdfunite figure[1-7].pdf learning_curves.pdf 合并矢量图，pdfinfo 核实七页，七张 PNG 通过完整性检查。未启动进一步扩量。

## L6 ε 敏感性
已核对 main 端点、两批独立 Bootstrap 及 G2 原序缓存，准备 CPU 重训。

已完成。原 DrKnow_base CPU 环境，python -m unittest tokenes_r.tests.test_g2 tokenes_r.tests.test_learning_curve 退出 0（8 项）。按 results/epsilon_sensitivity/REPORT.md 末尾命令运行 run、report 均退出 0，独立重跑 run 的 CSV 和配置 cmp 一致。20 次拟合，原序 8000 条，逐题 lookup.csv 仅本地保留，12000 行唯一，按数据集与折分母均核验，PNG 完整。L6 ε=0 和 0.1 完全相同，原 0.1 分数最大差 0。ε=0.2 零档 83%，原序 32.2%，仍低于闭卷 32.9%。未启动服务。自动审批拒绝向远程 main 推送，未发布。

## 多任务诊断
已核查 ε 实验取数和有序损失，准备仅用 CPU 运行。

已完成 CPU 五折 × 5 种子 × 2 模型。首次内划分遇到 FRAMES B 类单例，仅分层时合入 FRAMES C，重新在新目录运行。DrKnow_base 下按 results/multitask/REPORT.md 的 run、verify --coverage、report、verify 命令执行（out=tokenes_r/results/multitask），全部退出 0。python -m unittest tokenes_r.tests.test_g2 tokenes_r.tests.test_learning_curve 通过 8 项。主阈值 0.5 检索 1/5000，D 召回 0，原序 32.9% 与闭卷相同。未改旧结果，逐题输出仅本地。自动审批拒绝直接提交 main，未提交或推送。下一条复核命令为 /media/data/conda/dengxin/DrKnow_base/bin/python -m tokenes_r.experiments.multitask.verify tokenes_r/results/multitask 。

用户要求先上传。实验提交 823ed4d 已推送并核验 origin/main。随后按 results/multitask/NEED_DIAGNOSIS.md 末尾命令完成逐题诊断，退出 0。D 对 A 的可救分数 AUROC .5984，乘积 .5151。原始逐题预测仍仅本地保存。

## 检索敏感性加权
已检查旧实验、缓存与原损失求和方式。准备在 DrKnow_base 单线程 CPU 下核验基线、梯度与分组，再运行独立加权实验。

测试通过 11 项。初次单线程运行在 E0 逐题分数检查停止，第一折原实现也偏离约 7.47e-5。按 ε 复现设置改为 OMP/MKL 6 线程、OpenBLAS 1 线程，首折偏差回到 4.44e-16，重新跑完整实验，E0 已通过。未放宽容差。首次未完成输出移至本地 cache/sw-single-*。

DrKnow_base 下从仓库根目录执行 python -m tokenes_r.experiments.sensitivity_weighting.run tokenes_r/results/sensitivity_weighting，随后同目录参数依次运行 evaluate、plot、verify，最终退出均为 0。配对分析首次遇到 Arrow 字符串二维索引错误，改为布尔数组后重跑评估，未改变训练。python -m unittest tokenes_r.experiments.sensitivity_weighting.test_model tokenes_r.tests.test_g2 tokenes_r.tests.test_learning_curve 通过 11 项。125 次拟合均收敛，25000 条预测、成本及图表核验通过，主点 E1/E2/E3 原序 30.8/32.7/32.0%，未见可靠同成本提升。详见 results/sensitivity_weighting/REPORT.md。逐题数据仅本地。下一条复核命令为 /media/data/conda/dengxin/DrKnow_base/bin/python -m tokenes_r.experiments.sensitivity_weighting.verify tokenes_r/results/sensitivity_weighting 。

## 2026-12-30 · 任务二协议交接

已写入 [TASK2_RESCUE.md](docs/protocol/TASK2_RESCUE.md)，基线为 381ed708。已核对仓库中的历史汇总和读取逻辑，服务器缓存尚未实机核验，P0/P1 未实现、未运行。下一步在服务器仓库根目录按协议第 4 节做只读预检，使用第 6 节提示词执行。先核对两批数据的键与折，再重训新的原序 E0。旧任务二 0.5984 的标签不同。

### 任务二 v1 · 2026-12-30 10:53 UTC

原 main 含无关的本地修改，确认上游仅改任务二三份文档后执行 git fetch origin main 和 git merge --ff-only origin/main，至 faa6873。前后状态摘要和 diff 哈希一致。已读四份开发文档、v2 和任务二协议。无旧任务二断点。新路径 cache/task2_rescue/v1 已确认忽略。本机 CPU、DrKnow_base、G1 的 JDK 和 Anserini，禁用 CUDA 与联网加载。ujson 5.10.0 仅装至 cache/task2_rescue/deps，未改全局环境。测试命令 python -m unittest tokenes_r.tests.test_task2_rescue tokenes_r.tests.test_docs tokenes_r.tests.test_g2 tokenes_r.tests.test_learning_curve 退出 0，共 14 项。首次只读预检 python -m tokenes_r.experiments.task2_rescue.preflight v1 退出 0，34 项输入清单及模型指纹已核，清单 SHA-256 为 5a87e147add242274cd1ed34eb9dd51cc5241dc0498686ef990b283547a05f2c。尚无外折结果。下一步在同环境执行 python -m tokenes_r.experiments.task2_rescue.index_check v1 和分组冒烟审计。

10:55 UTC。index_check v1 退出 0，833 个文件全部按 index.sha256 复核。python -m tokenes_r.experiments.task2_rescue.audit v1 --smoke 退出 0，各集各批前 2 题，原题 440、新题 192 个槽位通过。逐条校验原始 Prompt 正文、顺序与种子，连接标签、历史证据及用量。下一条命令 python -m tokenes_r.experiments.task2_rescue.audit v1，输出仅在 cache/task2_rescue/v1/audit。

11:01 UTC。全池 audit v1 退出 0。原题 44,000、新增 24,000、原序 16,000 条，新增 6 次 API 失败均有成功终态。格式错/截断分别 13/33、0/9。原题 671 错、210 原序可救；新增 614 错、216 原序可救。无跨折或跨批规范化题面重复。已推送并核验早期审计实现 721d695。features.basic 在 DrKnow_base 退出 0，128,000 个位置对应 124,939 份文本，R65 逐列最大偏差 0。python -m tokenes_r.experiments.task2_rescue.corpus v1 退出 0，Lucene 9.9.1 的 contents 字段与 G1 原分析器，5,416 项 df、20 项独立分段复查。23 项测试通过。拟合前提交配置、统计和模型实现。下一步 python -m tokenes_r.experiments.task2_rescue.train v1 --smoke，随后运行 encode v1 prepare、smoke 和 CPU worker。P0 统计汇总和 P1 正式拟合尚未完成。

11:04 UTC。训练前实现 96a7c6a 已推送并核验。只读 freeze.json 的 SHA-256 为 811fd401fae4a8b14ebc41c8b8c50a438c7e788938f6bb6571c88846d21084f9。train v1 --smoke、encode v1 prepare、encode v1 smoke 均退出 0。折 0 条件训练/外折为 1145/140，E0 和 E1 收敛。分词 19,478,007 个 token，6 份文本右截断。文档批重复最大偏差 0，旧/新题各前 16 个 CLS 最大绝对差为 2.794e−7/0。下一步 bash tokenes_r/experiments/task2_rescue/encode_cpu.sh v1，低优先级、每插槽 9 个物理核，按 256 段原子保存，共 489 片。查 cache/task2_rescue/v1/logs/encode-*/ 下的日志与退出文件，恢复时复用同命令验签。

11:11 UTC。P0 已完成并独立复核，见 [P0 报告](results/task2_rescue/v1/P0_REPORT.md)。以 python -m tokenes_r.experiments.task2_rescue 为模块前缀，依次运行 p0 v1、p0_pairs v1、plots v1、verify_p0 v1，最终均退出 0。首次独立复核退出 1，旧 transition.csv 的表头为 B,A,B,C,D，按列名读取时覆盖首列。改用校验后的显式轴位置复核，未改原文件与冻结配置，失败留在 cache/task2_rescue/v1/logs/verify_p0.1.log。复算 68,000 条、2,000 题和历史多张汇总一致，九张主表再次生成逐字节相同。26 项测试通过，十张公开 CSV 无逐题字段，三套 PNG/PDF 已检查。两个低优先级 CPU 进程正在独立编码，进度看 cache/task2_rescue/v1/logs/encode-*/ 的 0.log 和 1.log。尚未正式运行全组 P1 或判断主假设。

### 任务二 v1 · 11:24 UTC 编码中

P0 提交 0042703 已推送核验。新增 [复现入口说明](docs/runbooks/TASK2_RESCUE.md)。从根目录执行 bash tokenes_r/experiments/task2_rescue/reproduce.sh v1，末尾分别接 tests、preflight、p0、prepare、status，各阶段已验证退出 0。首次 prepare 在封装命令误用 features.roots 处退出 1，保留原日志。改成 common.roots 后完整通过，没有改动冻结模块。复核 2,000 行源特征，Q、R65、R、C 的最大绝对误差分别为 0、1.78e−15、2.49e−14、3.55e−15。33 个测试通过。P1 主程序、复算、图表与成本代码已就绪，正式拟合和最终产物仍待编码结束后验证。

tmux 会话 task2-rescue-v1 于 11:04:17 UTC 启动，日志在 cache/task2_rescue/v1/logs/encode-20261230T110417Z-eFoW。11:24 已验证 45/489 个分片，11,520/124,939 份唯一文本。无服务或 GPU 操作。下一条命令为 bash tokenes_r/experiments/task2_rescue/reproduce.sh v1 status。进程完成后检查控制器退出码为 0，再执行同入口 finish 和 verify；如中断且控制器无活动，先用 encode 恢复。不得根据外折结果改动冻结配置。

### 任务二 v1 · 12:05 UTC 设备授权与分阶段拟合

入口与复核程序 f12aefa 已推送核验。使用冻结的 fit_fold 提前运行 python -m tokenes_r.experiments.task2_rescue.early v1 prepare 和 early_scores v1，两者退出 0。六组各覆盖 671 题，文件保留在 cache/task2_rescue/v1/early。显式列举题对复算吻合。E0、E1、E2、E1-65 的同集同折 AUROC 分别 0.5374、0.5406、0.5293、0.5524，两参照为 0.5。配置、抽样与判定条件不变，主比较未出。11:48:47 启动两个空闲物理核单线程协助主进程，调用冻结的编码函数。

12:00 UTC 用户单独授权本地空闲 RTX 4090。唯一该型号卡在检查时连续 0% 利用率、15 MiB、无计算进程。仅将其用于本地冻结 BGE-M3 的 FP32 文档推理。12:02:02 UTC 从根目录执行 TASK2_AUTHORIZED_GPU="$APPROVED_CARD" bash tokenes_r/experiments/task2_rescue/encode_gpu.sh v1，CUDA 11.8 停用 TF32，独立设备清单 SHA-256 e476f8e0fb44ac19a21948975a9ac69cf2d4ebd65d783c9969ba1c33806c426e。固定 16 段重复最大绝对差 0，与 CPU 比较为 4.545e−7。验证后按身份与锁停止本任务四个 CPU 编码进程，两个控制器退出 143。保留已完成的 126 片、32,256 段用于交叉复核。独立 GPU 运行每个唯一文本一次，不混用两套分片，未改原训练前清单或历史产物。新日志在 cache/task2_rescue/v1/logs/cuda-20261230T120202Z-PpJ7。

再次执行 bash tokenes_r/experiments/task2_rescue/reproduce.sh v1 prepare 退出 0。四组单测共 35 项通过，四个 Bash 入口语法通过。运行状态看 bash tokenes_r/experiments/task2_rescue/reproduce.sh v1 status。已衔接编码完成后执行同入口的 finish 和 verify。正式 D/S 和全组评估待完成，尚未判断假设。

12:08 UTC。设备与提早拟合实现 f974c4d 已推送核验。GPU 已写 410/489 片。完成 CPU 重叠部分的只读数值抽查。首次临时抽查漏写 shards 子目录，文件定位失败，没有计算或写模型。改正路径后复核全部 32,256 段，逐向量最大绝对偏差的 P95 为 4.32e−7，最大 8.43e−5，2 段超过固定批对照的 1e−5 参考值。33,119 个相关段落位置的问段内积最大绝对差为 9.15e−6。固定 16 段门槛保持，新增全重叠统计明确标为实测。独立校验增加负例子组全部区间和错配分布复算。bash tokenes_r/experiments/task2_rescue/reproduce.sh v1 tests 再次 35 项通过，退出 0。待 GPU 结束后核对正式训练与独立复算的退出记录。

### 任务二 v1 · P0/P1 正式结果与独立复核

核验实现 6d9c1d0 已推送。12:09:16 UTC 本地 4090 编码退出 0，经检查已无计算进程，显存使用 15 MiB、利用率 0%。独立 GPU 目录 489/489 片、124,939 个唯一文本、6 个右截断。编码墙钟 397.839 秒，进程 433.595 秒。至此释放 GPU，余下均用 CPU。设备切换部分成本及偏差见 [P1 报告](results/task2_rescue/v1/P1_REPORT.md)。

12:09:15–12:10:33 UTC 从根目录执行 bash tokenes_r/experiments/task2_rescue/reproduce.sh v1 finish，六个步骤均为 0，日志在 cache/task2_rescue/v1/logs/finish-20261230T120915Z-d6sp。每种方法每个种子各 671 道原题闭卷错题，210 正、461 负，合计 19,459 个折外概率，仅留本地。135 个逻辑回归均收敛，另有 10 次参照。核心配置、特征函数和阈值未改变。E4 0.5840，E0 0.5374，主差 +0.0466 [−0.0012, +0.0958]。相对错配均值 +0.0561 [+0.0124, +0.0987]。主差跨零，**未达到两项同时为正的支持条件**。E3−E1 的 +0.0515 [+0.0158, +0.0869] 是未校正的次要发现。

12:10:33–12:12:46 UTC 执行 bash tokenes_r/experiments/task2_rescue/reproduce.sh v1 verify，退出 0。35 项测试通过。逐题历史标签、六组特征、145 份模型与参照、独立题级重抽、3,476 个组内题对、2,730 个指标区间、392 个配对区间、300 个错误分组区间均已核对。第 0 折重放 29 个变体，最大概率差 0，混淆矩阵差异 0。15,953 次统计比对最大绝对误差 8.88e−16。43 份汇总与图在临时目录复算后字节一致，核实 9 份 PNG 和 9 份 PDF 的可读性。

12:13:11 UTC 额外执行 bash tokenes_r/experiments/task2_rescue/reproduce.sh v1 resume。全部科学结果校验和保持，已完成分片与模型复用，未重新占卡。末段 test_docs 在 P1 报告先于总报告写完时检测到 REPORT.md 链接尚无目标，12:14:52 退出 1。两个报告写完后相同 35 项测试已通过，保留第一次的 recovery-attempt.log。12:15:18 开始再次完整检查断点恢复，记录在 logs/recovery-complete.log。所有原始运行和中止记录均保留。

12:19:10 UTC。v1 resume 全流程 28 个步骤均退出 0。恢复前后 47 项哈希相同，包含全部 44 个非 Markdown 发布文件和本地 OOF、freeze.json、dense.npz。发布前再对照 CSV 抽查 P0 报告 195 项、P1 表格 367 项数值，核验 49 项实现指纹与 Git 对象一致。临时文档数值检查首次无法解析带千位分隔符的整数，清除格式符后通过，未改实验数据。仅提交任务二目录、单测、运行手册、计划进度及脱敏结果。见[总报告](results/task2_rescue/v1/REPORT.md)。本轮 P0/P1 验收完成，主假设证据不足，保留全部结果，在此停止等待审阅。仅复核可从根目录执行 bash tokenes_r/experiments/task2_rescue/reproduce.sh v1 verify。

## 2026-12-30 UTC · Conditional Rescue P2/P3 预注册

12:36 UTC 起。用户解除 P1 后停止限制并批准 P2/P3。已读开发规则、计划、交接、README、v2、任务二协议、P0/P1 三份报告、多任务与 need 诊断、G2。main 与 git ls-remote origin refs/heads/main 均为 ed1ac1c。原有未提交改动与逐题文件保持，本轮只按明确路径暂存。PowerEdge 空余磁盘约 1.3 TiB，40 个逻辑核。DrKnow_base Python 3.13.13，numpy 2.5.2、scipy 1.18.0、sklearn 1.9.0、torch 2.7.1+cu118，CUDA_VISIBLE_DEVICES 为空。复用 v1 的 slots、basic、dense、489 个正式向量分片、历史 OOF 与折参数。原题的缓存平均输入 110.535、268.317、427.848、743.623、1377.530、2651.965、5193.168、10278.489。确认新目录 cache/task2_rescue/p23v1 被忽略。

本轮[协议](docs/protocol/RESCUE_P23.md)和[配置](docs/protocol/RESCUE_P23.json)先于实施冻结。尚未拟合或查看新实验效应。初始验证从根目录执行 python -m json.tool tokenes_r/docs/protocol/RESCUE_P23.json 和 python -m unittest tokenes_r.tests.test_docs，均退出 0。下一步实现缓存验签、纯 CPU 模型和测试，随后 seed 42，保留中期快照后再跑其余种子。

### 12:47 UTC · 训练前

协议提交 016b75a 已推送并核验 main。先在 p23v1 完成 prepare、train smoke、logistic history。以 python -m tokenes_r.experiments.rescue_p23 为模块前缀。预处理重验 489 个正式分片与全部 42 列 D，一致。7 组 2 轮以内的训练子集冒烟成功。MTL 的 positive_index 初次被当成整数字符串，退出 1，改成先验证 1–7 整数值再读取后退出 0；原五折 L6 分数、MTL 九个历史策略核验通过。只读源盘，无新增编码。测试 python -m unittest tokenes_r.tests.test_rescue_p23 tokenes_r.tests.test_task2_rescue tokenes_r.tests.test_docs tokenes_r.tests.test_g2 tokenes_r.tests.test_learning_curve 两次均 47 项通过。bash -n tokenes_r/experiments/rescue_p23/run.sh 通过。

为逐个匹配 P1 供体，把分组排序字段从布尔恢复为原始批次名称并增加 P1 映射断言。该修改早于正式拟合及对照，未查看实验效果。保留工程冒烟目录，按同一冻结配置在新目录 p23main 重验和正式运行。下一条命令 bash tokenes_r/experiments/rescue_p23/run.sh p23main prepare，完成后同入口 first。当前尚未产生新模型正式外折指标。

### 12:59 UTC · preliminary 单种子

训练前提交 a22ad46 已推送并核验。DrKnow_base 由仓库根运行 bash tokenes_r/experiments/rescue_p23/run.sh p23main prepare 及同入口 first，12:47:59–12:49:15、12:49:16–12:49:33 UTC，退出均 0。正式验签与七组训练子集冒烟完成，P1 三份对照概率最大差 0，120 次对照拟合和 150 个固定任务输出拟合成功，随后 seed 42 完成 35/35 神经网络折次。日志位于 cache/task2_rescue/p23main/logs。各单模块依次运行 collate、route、classification、routing_eval、mechanism、audit、verify，均退出 0。原始导出独立检查 68,000 个键。新增路由测试后运行同入口 tests 共 55 项通过，preliminary 复用已签名输出和复算检查表，退出 0。45 类 3,944 次比对，折 0 七个模型全量从头重训完全相同，P2 主差区间误差 0，P3 配对差和区间最大误差 1.67e−16。

[中期结果](results/task2_rescue/p23main/preliminary/REPORT.md)只含 42。P2 同集同折 M3−M2 为 −0.00086 [−0.00690, +0.00490]。Fixed-8 成本 1377.530，P3 为 −0.270 个百分点 [−0.538, +0.043]。两项均未支持提升。中报推送并核验后下一条为 bash tokenes_r/experiments/rescue_p23/run.sh p23main rest，然后同入口 final，冻结设计不变。
