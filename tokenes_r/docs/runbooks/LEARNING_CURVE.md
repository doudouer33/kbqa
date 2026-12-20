# G2 后续诊断

在 kbqa 根目录操作。只复用旧数据，扩量入口不读正式测试集。首次使用独立缓存。原 G2 未通过的结论不变。

```bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
w=tokenes_r/cache/learning_curve-2000
mkdir -p "$w" tokenes_r/results/learning_curve
export MPLCONFIGDIR=$PWD/$w/mpl PYTHONPATH="$PWD:$PWD/$w/deps"
py=/media/data/conda/dengxin/DrKnow_base/bin/python
lc=tokenes_r.experiments.learning_curve
r=/media/data/conda/dengxin/vllm/bin/python
g=/media/data/hnu2021/dengxin/tokenes-r/wiki-20231101.en
export JAVA_HOME=$g/jdk PATH=$g/jdk/bin:$PATH
"$r" -c 'import ujson' || "$r" -m pip install --no-deps --target "$w/deps" ujson==5.10.0
"$py" -m "$lc.check"
"$py" -m "$lc.train"
"$py" -m "$lc.metrics"
"$g/env/bin/python" -m "$lc.prepare"
test -s "$w/features.npz" || "$py" -m tokenes_r.routing.encode /media/hnu/LLM/bge-m3 "$w/questions.jsonl" "$w/features.npz"
"$r" -m "$lc.reader" --prepare
```

检查当前共享服务、本机 18000 转发、卡 3 第三方进程、空队列和资源余量。窗口内仅切换原有两个模型。旧 V6 并发对照产生输出差异，继续按单请求执行。以下窗口总时长含 900 秒恢复预留（第二窗口起）。专用远端 tmux 按时限或清理请求自动恢复。如中断，先确认 7B 恢复和 18001 关闭，再用同一目录和不同日志启动下一窗口。只补缺失或可重试的请求。已收到响应而未提交 SQLite 时崩溃仍可能重发。运行中从日志查看进度，避免锁住 SQLite。

```bash
tmux new-session -d -s lc-reader "bash tokenes_r/experiments/learning_curve/window.sh 72000 >$w/window-$(date +%s).log 2>&1"
tail -n 5 "$w"/reader/gpu-*/generate-*.log
```

验证 7b-restore.status、7b-restored-service.json 和退出状态后运行下列命令。审计要求 24,000 个唯一终态键。每个模型从头拟合，按训练索引、特征、标签、方法、正则和训练代码缓存。相同权重可复用，验证题始终只取原折。

```bash
"$r" -m "$lc.reader" --audit
"$py" -m "$lc.labels"
"$py" -m "$lc.train" --full
"$py" -m "$lc.metrics" --full
"$py" -m "$lc.intervals"
"$py" -m "$lc.plot"
```

metrics.csv 保存逐折、逐种子、五折均值与 pooled 验证数据，summary.csv 给出种子均值与样本标准差。variant 的 main 是五组主试验，four 是仅四组等比例，scaled 是五组固定相对正则。subset 的 expandable 在主试验中只改变统计范围。训练对 A 监督，验证对 B 稳健硬标签，L6 的验证软标签用原 bootstrap 对 B 生成。loss 为每题七个阈值的加权 BCE 之和（正类权重 2）加 L6 的 KL，hard_loss 仅含前项。均不含正则。δ=0.5，Macro-F1 固定八类，零分母记零。恒零预测无可定义的相关系数和概率损失。分布列是各档比例。bootstrap.csv 为问题分层配对 1,000 次的 95% 百分位区间，固定 OOF 输出，每次先按种子分别计算相关再平均。
