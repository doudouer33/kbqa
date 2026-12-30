# 任务二 P0 / P1 离线复现

[冻结协议](../protocol/TASK2_RESCUE.md) · [执行脚本](../../experiments/task2_rescue/reproduce.sh) · [总报告](../../results/task2_rescue/v1/REPORT.md) · [P0 中文报告](../../results/task2_rescue/v1/P0_REPORT.md) · [P1 中文报告](../../results/task2_rescue/v1/P1_REPORT.md)

## 前提与隔离

在 kbqa 仓库根目录执行。原始观测、题键、向量、索引、模型和逐题预测不在 Git 中。需要已授权、未改动的服务器缓存。不要启动历史流水线。原始问题只取试点缓存的四个 train 和 FRAMES-dev。新结果写入 `tokenes_r/results/task2_rescue/<run_id>/`，可识别数据全部位于忽略的 `tokenes_r/cache/task2_rescue/<run_id>/`。原始输入和 Lucene 索引只读，全程 Hugging Face 离线。默认 CUDA 不可见。只有特别授权的文档编码子进程可以看到指定设备。

- 默认从 [G2 清单](G2_RUNBOOK.md) 和 [扩量清单](LEARNING_CURVE.md) 仅读取路径字符串，不执行清单中的命令。可用 `TASK2_PYTHON`、`BGE_MODEL`、`G1_HOME`、`TASK2_JAVA_HOME`、`ANSERINI_JAR` 指定同版本本地资源。Python 解释器名应为 python。模型与 JAR 校验历史 SHA-256，索引路径来自同批 BM25 manifest。
- 运行环境为 Linux、Python 3.13.13、NumPy 2.5.2、SciPy 1.18.0、scikit-learn 1.9.0、pandas 3.0.5、Torch 2.7.1+cu118、Transformers 5.15.1、tokenizers 0.22.2、ujson 5.10.0、Matplotlib 3.11.1、Pillow 12.3.0。需要 Bash、taskset、flock、sha256sum、pdfinfo。G1 使用 JDK 21、Pyserini 1.2.0 附带的 Anserini 1.1.1 和 Lucene 9.9.1。
- 历史 ujson 扩展针对 Python 3.12。v1 在本任务的忽略目录中安装了 Python 3.13 对应构建。新机器缺少此依赖时，可用兼容的本地轮子执行以下命令。复现入口本身不安装包、不请求模型或远端服务。

```bash
py=${TASK2_PYTHON:-$(awk -F= '/^py=/{print $2;exit}' tokenes_r/docs/runbooks/G2_RUNBOOK.md)}
"$py" -m pip install --no-index --no-deps --target tokenes_r/cache/task2_rescue/deps \
    --find-links "$LOCAL_WHEELS" ujson==5.10.0
```

## 已有 v1 的检查与新运行

```bash
runner=tokenes_r/experiments/task2_rescue/reproduce.sh
bash "$runner" v1 status
bash "$runner" v1 verify
```

`status` 校验已完成的断点与文档分片，显示原始时间戳、文档数、非填充 token 数和按当前吞吐估计的剩余时间。`verify` 需要完整的本地 v1 运行目录。它检查冻结哈希、测试、历史输入、逐题标签、文档向量、特征、映射、五折模型、独立统计与图表，另重训第 0 折做复核。最终公开的 csv 与图可由本地运行再生。中文报告记录 v1 的分析和解读，脚本不会自动改写。

独立全流程复现请使用未占用的 run_id，不把新计时写回 v1。同一 run_id 中断后仍使用同一条 resume 命令。只执行任务二的 P0 与 P1。

```bash
runner=tokenes_r/experiments/task2_rescue/reproduce.sh
bash "$runner" replay01 resume
```

默认复现使用 CPU。要复现 v1 的实际文档后端，仅在本次运行获得特定本地 RTX 4090 的独立授权、空闲且已有设备编号环境变量时，用下面的命令代替上面 replay01 的全流程命令。不要根据历史授权自动占用设备。

```bash
runner=tokenes_r/experiments/task2_rescue/reproduce.sh
TASK2_AUTHORIZED_GPU="${APPROVED_CARD:?specify the authorized GPU index}" bash "$runner" replay4090 resume
```

v1 先封存缺省 CPU 配置。用户随后授权本地空闲 4090。设备检查先核对型号、占用、进程与物理卡身份。补充执行清单 `bge/cuda/device.json` 在文档 GPU 推理前写入，绑定原始清单、分词文件、实现、精度、批次和 CPU 参考。CUDA 11.8，驱动 580.159.03，强制确定性算法，关闭 TF32，FP32 权重及运算，不用混合精度。GPU 先复算固定 16 段，重复和跨设备最大绝对偏差均须小于 1e−5。新运行目录 `bge/cuda/shards` 使用单一设备、每个唯一文本一次，独立于中止的 CPU 分片。对重合文本另复核两套向量，CPU 部分产物只计校验与已花成本。检查已完成的 GPU 运行无需 GPU。不同设备下浮点末位允许有差异。

如需分阶段运行，以下命令与 resume 的顺序一致。长任务在可保持连接的会话中执行。

```bash
set -e
runner=tokenes_r/experiments/task2_rescue/reproduce.sh
run=replay02
bash "$runner" "$run" preflight
bash "$runner" "$run" p0
bash "$runner" "$run" prepare
bash "$runner" "$run" encode
bash "$runner" "$run" finish
bash "$runner" "$run" verify
```

| 阶段 | 内容 | 核心断点（相对本地运行目录） |
|---|---|---|
| tests | 本任务与原 test_docs、test_g2、test_learning_curve | logs 下的退出码 |
| preflight | 测试、历史输入、权重与查询行序指纹、索引逐文件验证 | preflight.json、index_check.json |
| p0 | 18 题冒烟、全体终态及五折、P0a–f、区间与三图、独立重算 | smoke_audit、audit/labels.csv、audit/slots.npz、p0.json |
| prepare | Q/R、只读 df、独立特征复算、写入只读训练清单、E0/E1/身份首折冒烟、不依赖文档的六组五折、分词、BGE 固定输入 | features、freeze.json、smoke_fit、early、bge/plan.json、bge/smoke.json |
| encode | FP32 按长度分桶，每批至多 16，256 段一片 | bge/shards 或 bge/cuda/shards、logs 下对应日志 |
| finish | 验证并组装所有分片、D/S、训练与错配、统计、成本表和图 | bge/complete.json、fit、evaluation |
| p1 | 已完成 P0 时连续执行 prepare、encode、finish | 同上 |
| verify | 重算、复训、复查与脱敏边界检查 | results 下的 checks.csv 和本地 logs |

每次入口使用唯一日志目录，steps.tsv 记录起止 UTC、退出码和命令。进程失联时先查 status 和日志，确认没有活动控制器后再恢复。只复用相同输入、实现、配置及内容校验匹配的分片。变化、损坏或不可恢复时保留故障目录，使用新 run_id。默认每个 CPU 插槽 9 个物理核，最多两个低优先级进程，其他数值计算默认单线程。可设 `DOC_THREADS` 适配可用物理核数，在新目录重新验证固定输入偏差。计时、RSS 与机器负载有关。

v1 的运行调度如下。两路 CPU 主进程启动后，用 `bash tokenes_r/experiments/task2_rescue/assist_cpu.sh v1 154 20 "$SPARE_PHYSICAL_CORES"` 调用了另外两个空闲的物理核。每进程单线程，从第 154 和 155 片起各隔 20 片。它们只在本次由 CPU 过渡的过程中使用，新运行不需要该步骤。设备切换后，四个 CPU 进程按身份和文件锁确认后停止，两个控制器均退出 143。写完的 CPU 分片保留。若 CUDA 分片已存在而任务未完成，恢复须有授权并通过相同硬件、驱动与哈希检查，入口不会自动退回 CPU 混算。

prepare 在训练冒烟后提前拟合 E0、E1、E2、E1-65、常数与身份参照，计算预注册的组内指标并保存到本地 early。finish 用硬链接登记相同的模型数值文件，保留原训练依赖并补充完整特征清单，再拟合余下方法。复核程序核对每个文件、点估计和区间。这两步之间没有选参。所有计算只依赖题内冻结输入及相应训练分区。

## 核对重点

1. P0 逐题文件只在本地。预期 2,000 个题键，68,000 个有效观测，低档不重复。逐条验证同题的段落与预算，独立复核原序 16,000 条、单次首个成功档和历史统计。P0 合并仅用于描述。
2. 训练前清单包含实现哈希、全部特征名及列顺序、唯一主比较和统计约定。仅在训练分区闭卷错题上按列计算均值和总体标准差。低于 1e−8 的列置零，每块除以原始维数平方根。sklearn 1.9 的 l1_ratio=0.0 对应 L2，带截距、C=1、lbfgs、tol=1e−8、上限 3,000，阈值固定 0.5。新题不能进入外折。每种常规方法和每个错配种子只在正式流程拟合一遍。
3. 保存的模型为可重放的数值数组，含系数、截距、类别、训练折均值和标准差、特征列、训练与外折行号、供体行号、外折概率。行号按原题文件后接新增题文件，关联见 features/basic.npz 的 keys 与 fit/partitions.csv。错配按数据集和批次独立切块、按 S 分词的去重前长度和完整字符串键排序。每种子单独生成随机数流，按折、训练后外折、分组键排序依次非零循环位移，R/D/S 共用供体。
4. 统计先按完整字符串题键稳定排序。P1 按数据集 × 外折 × Z 分层，种子 42，每次所有方法共享题级频数。对每次重抽先逐种子计算指标，再平均错配指标。独立复核重新抽行号、显式列举正负题对、以另一种累计顺序计算 AP 与 AUROC，并按 scikit-learn 复核点估计。区间只针对固定折、类别组成和预测。
5. 不把概率诊断转换成预算策略。此流程无 P2/P3 入口。历史结果和旧 G2 判定保留。
