"""Render the audited run. Pass the same output directory as run.py."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ...labels.budget import K

out = Path(sys.argv[1]) if len(sys.argv)>1 else Path('tokenes_r/results/epsilon_sensitivity')
labels,models,hits,perf,mix,lookup = [
    pd.read_csv(out/(s+'.csv')) for s in ('labels','models','accept','performance','mixture','lookup')]
overall = perf[perf.dataset=='all']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10,
                     'axes.edgecolor':'#8696a3','text.color':'#183349','axes.labelcolor':'#183349'})


def finish(fig,name):
    fig.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight')
    plt.close(fig)


def plots():
    fig,axes = plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    fixed = overall.iloc[:8]
    for ax,zoom in zip(axes,[False,True]):
        ax.grid(axis='y',alpha=.22)
        ax.set_title('Low-cost detail' if zoom else 'Full budget range',loc='left',weight='bold')
        ax.plot(fixed.input,100*fixed.acc,'o-',color='#54697a',lw=1.5,label='Fixed k')
        for r in fixed.itertuples():
            ax.annotate(f'k={int(r.docs)}',(r.input,100*r.acc),xytext=(0,8),
                        textcoords='offset points',ha='center',fontsize=8)
        for r,c,m,s in zip(overall.iloc[8:].itertuples(),['#00776c','#da691d','#7045ab','#0073be'],
                           ['^','o','x','D'],[90,175,65,62]):
            ax.scatter(r.input,100*r.acc,s=s,color=c,marker=m,label=r.strategy,zorder=4,
                       **({'facecolors':'none'} if m=='o' else {}))
        if zoom:
            ax.set(xlim=(90,460),ylim=(24.8,34))
        else:
            ax.set(xlim=(-500,11000),ylim=(24,42))
            ax.legend(frameon=False,loc='lower right')
        ax.set_xlabel('Mean input tokens')
        ax.set_ylabel('End-to-end String Acc (%)')
    finish(fig,'cost')
    fig,axes = plt.subplots(1,3,figsize=(12,4),sharey=True,layout='constrained')
    for ax,e,m in zip(axes,[0,.1,.2],models.model[1:]):
        sub = lookup[lookup.strategy==m]
        ax.set_title(m,weight='bold')
        ax.grid(axis='y',alpha=.22)
        for offset,col,color,title in [(-.2,f'B_{e:g}','#1b668c','B hard label'),
                                       (.2,'k','#e38038','OOF prediction')]:
            v = sub[col].value_counts().reindex(K,fill_value=0)/10
            ax.bar(np.arange(8)+offset,v,.38,color=color,label=title)
            ax.text(offset,v.iloc[0]+2,f'{v.iloc[0]:.1f}',ha='center',fontsize=8,rotation=90)
        ax.set(xticks=np.arange(8),xticklabels=K,xlabel='Budget k',ylim=(0,100))
    axes[0].set_ylabel('Validation questions (%)')
    axes[0].legend(frameon=False)
    finish(fig,'distribution')


def table(header,rows):
    return '\n'.join('|'+'|'.join(map(str,row))+'|' for row in
                     [header.split('|'),['---']+['---:']*header.count('|'),*rows])


def accuracy(scope):
    return table('策略|AcceptAcc(0)|AcceptAcc(0.1)|AcceptAcc(0.2)',
                 [[r.strategy,*[f'{v:.2%}' for v in r[-3:]]] for r in hits[hits.scope==scope].itertuples()])


def performance(d):
    return table('策略|End-to-End String Acc|平均检索文档数|平均 Input Tokens|平均 Output Tokens|平均 Total Tokens',
                 [[r.strategy,f'{r.acc:.1%}',*[f'{v:.3f}' for v in r[-4:]]]
                  for r in perf[perf.dataset==d].itertuples()])


plots()
report = """# L6 的 ε 敏感性 · String Acc

**原序回答效果没有超过闭卷。** 1000 题中固定 k=0 答对 329 题，L1 答对 323 题，L6 按 ε 从小到大分别答对 319、319、322 题。四个模型均多用输入 Token。同成本上凸包也有相同结论。结果只描述固定验证池，未做显著性检验，不改变 G2 判定。

## 数据与训练

只读 learning_curve-2000 和原 G2 缓存，Qwen2.5-14B、reader-en-v6、BM25 原序。原五组各 200 题，每折各留 40 题，其余 800 加四组新增训练题各 250，共 1800。FRAMES 用 dev，其他用 train。未访问正式测试集，未启动服务、检索或生成。

沿用 main 的归一化 BGE-M3 1024 维 CLS、有序头、L-BFGS-B、½‖w‖²、δ=0.5。每折核验 42–46 五个种子在端点排序后索引完全一致，按原实现每种配置每折拟合一次，共 20 次。不加载拟合缓存。高档 A 取排列 0–3，B 取 4–7，低三档共享穷举。L=均值−0.5×SE，高档 SE 为样本标准差除以 2，低档为零。对每档独立比较 L≥max L−ε，硬标签选最小合格档。Bootstrap 每题每个高档有放回抽 4 次，重复 200 轮，内部使用同一训练 ε。原始、新增两批分别以 42 初始化。

## 表 1　稳健硬标签题数与可接受集合

A 为 2000 道训练池去重题，B 为原始 1000 道 OOF 验证题。各 k 列为题数，集合大小为每题平均档数。

"""
report += table('组|ε|'+'|'.join(f'k={k}' for k in K)+'|平均集合大小|全档可接受',
                [[r[0],f'{r[1]:g}',*r[3:11],f'{r[-2]:.3f}',f'{r[-1]:.1%}']
                 for r in labels.itertuples(index=False,name=None)])
report += """

四次二元观测给出的高档 L 只可能为 0、0.125、约 0.35566、0.625、1，低档只有 0、0.5、1。最小正间距 0.125，故 ε=0 和 0.1 必然等价，重采样也一样。已逐元素验证两组 A 硬软标签、B 集合及 OOF 输出完全相同。

## 表 2　训练与预算预测

训练取五折均值，L1 对 A 原序单次最小正确档（全错取零），L6 对各自 A 稳健硬标签和软分布。验证汇合五折，全部模型统一对 B ε=0.1 硬标签，L6 验证 KL 也固定对 B ε=0.1 的 Bootstrap 分布。Spearman 比较连续分数 wᵀh 与对应硬标签。Loss 为逐题七阈值加权 BCE 之和的均值（正类权重 2），L6 加 KL，均排除正则。训练目标随 ε 变化，L1 无 KL，不能直接按损失跨目标排名。Macro-F1 固定八类，零分母取零。

"""
report += table('模型|Train Loss|Val Loss|Train Spearman|Val Spearman|Exact Acc|Macro-F1|预测 k=0|相差≤1档',
                [[r.model,*[f'{v:.4f}' for v in r[2:6]],f'{r.exact:.1%}',f'{r.macro_f1:.4f}',
                  f'{r.zero:.1%}',f'{r.within_one:.1%}'] for r in models.itertuples()])
report += """

![同一 ε 下 B 硬标签与 OOF 预测分布](distribution.png)

图中各面板用对应 ε 的 B 标签展示分布。ε 提至 0.2 后，A 零档由 74.3% 升至 78.4%，B 由 74.3% 升至 78.0%，预测由 76.4% 升至 83.0%。放宽容差加剧集中。虽然 Exact 和 Macro-F1 上升，但恒零 Exact 已有 74.3%，验证排序相关仍接近零。

## 表 3　B 组可接受集合命中率

固定每题预测后再独立改变评估 ε，逐档查集合，无连续区间假设。

""" + accuracy('all') + """

## 表 4　1000 题原序回答与成本

所有策略使用相同题键。按预测档查 order_id=0 的实际 String Acc 和用量，文档数指送入 Reader 的段落数。8000 条原序记录完整，7994 正常、3 格式错误、3 截断，按冻结评分保留。输入与 G2 一致，总量与引擎 usage 核对，Token 无缺失。未测在线延迟。

""" + performance('all') + """

![回答质量与输入成本](cost.png)

橙圈与紫叉完全重合。ε 从 0.1 提至 0.2，平均输入减少 93.282 Token，净多答对 3 题。固定 k=64 达到 40.5%，同时平均输入超过一万 Token。固定 k=0 在质量和成本上均优于四个动态模型。分组有例外，如 FRAMES 上 L6 ε=0.2 比闭卷多对 2 题，但 NQ 和 TriviaQA 分别少对 2 和 6 题。

## 同输入成本的固定策略混合

对固定档总体均值调用 G2 的 hull 和 match，在上凸包相邻点间线性插值。四个模型的目标成本都落在 k=0 与 8 之间。混合与题目无关，报告期望值。此处为同池描述性前沿，不用它调整模型预测。各数据集的独立前沿权重见 mixture.csv。

"""
report += table('模型|输入|k=8 权重|动态 Acc|混合 Acc|动态减混合（百分点）',
                [[r.strategy,f'{r.input:.3f}',f'{r[-4]:.2%}',f'{r.model:.2%}',f'{r.mixture:.2%}',
                  f'{r.gap_pp:+.2f}'] for r in mix[mix.dataset=='all'].itertuples()])
report += """

## 全错题诊断

按原序八档全部答错计，461/1000（46.1%），排除后 539 题。原序失败的题在扰动后可能答对。

""" + accuracy('original') + """

按 B 组所有档位的全部观测均错计，414/1000（41.4%），排除后 586 题。这 414 题的 L 全为零，任意策略必然命中，解释了部分高命中率。两种筛选独立进行，仅用于诊断。

""" + accuracy('B')
for d in perf.dataset.unique()[1:]:
    report += f'\n\n## {d} · 200 题\n\n'+performance(d)
report += """

## 复核与复现

ε=0.1 的 A 硬软标签、B 硬标签与历史数组完全一致。L1 与 L6 ε=0.1 的逐题分数对五个历史种子的最大绝对差均为 0。与 learning_curve/summary.csv 的 main N=1800 训练折均和 pooled 验证指标最大差小于 5×10⁻⁹（CSV 有效位数）。checks.csv 保存核对值，folds.csv 保存逐折指标。lookup.csv 含 12 策略逐题键、折、分数、预测、实际成本和命中标记。config.json 记录输入指纹与环境。

从 kbqa 根目录执行，使用原学习曲线 CPU 环境及全新输出目录。

```bash
set -e
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6
py=/media/data/conda/dengxin/DrKnow_base/bin/python
out=$(mktemp -d tokenes_r/results/epsilon-replay-XXXXXXXX)
export MPLCONFIGDIR="$out/mpl"
"$py" -m tokenes_r.experiments.epsilon_sensitivity.run "$out"
"$py" -m tokenes_r.experiments.epsilon_sensitivity.report "$out"
```
"""
(out/'REPORT.md').write_text(report.rstrip()+'\n')
