"""Publish only after audited full-size metrics and paired intervals exist."""
import json
import pandas as pd
from .check import OUT, WORK


def main():
    data=pd.read_csv(OUT/'summary.csv')
    ci=pd.read_csv(OUT/'bootstrap.csv')
    labels=pd.read_csv(OUT/'labels.csv')
    audit=json.loads((WORK/'reader/summary.json').read_text())
    assert sum(audit.get(k,0) for k in ('ok','format_error','truncated'))==24000
    def get(n,m,v='main',subset='all',split='validation'):
        fold='pooled' if split=='validation' else 'mean'
        r=data[(data.variant==v)&(data.n==n)&(data.method==m)&(data.subset==subset)&
               (data.split==split)&(data.fold==fold)]
        assert len(r)==1
        return r.iloc[0]
    def interval(v,sub,k):
        r=ci[(ci.variant==v)&(ci.subset==sub)&(ci.comparison==k)].iloc[0]
        return f'{r.estimate:+.4f} [{r.low:+.4f}, {r.high:+.4f}]'
    lines=['# G2 后续学习曲线 · String Acc','',
        '固定原 1,000 题五折，新增四组各 250 题只用于训练。所有准确率均衡量预算档位。原 G2 结论不变。详见[复现与指标](../../docs/runbooks/LEARNING_CURVE.md)。',
        '',f"14B 共 24,000 个终态。格式错误 {audit.get('format_error',0)}，截断 {audit.get('truncated',0)}，拒答 {audit['refusal']} / {audit['ok']} 个可解析答案。输入 {audit['input']:,}、输出 {audit['output']:,} token。完整状态见缓存 reader/summary.json。",
        '', '## 泛化与拟合','',
        '|N|方法|训练 A 折均 ρ|验证 B OOF ρ ± SD|平均损失 训练 / 验证|Exact k|Macro-F1|相差 ≤1 档|预测零档|',
        '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    methods=['L1','L6']
    for n in sorted(data[data.variant=='main'].n.unique()):
        for m in methods:
            a=get(n,m,split='train')
            b=get(n,m)
            lines.append(f'|{n}|{m}|{a.rho_mean:.4f}|{b.rho_mean:.4f} ± {b.rho_std:.4f}|{a.loss_mean:.3f} / {b.loss_mean:.3f}|{b.exact_mean:.1%}|{b.macro_f1_mean:.4f}|{b.within_one_mean:.1%}|{b.pred_0_mean:.1%}|')
    lines+=['','每个点取五个抽样种子均值，SD 为样本标准差。完整训练池端点没有抽样波动。训练 A 与验证 B 的目标不同，较大的差距提示拟合训练监督后泛化有限，不能仅凭差距区分过拟合和监督噪声。恒零基线 Exact k 74.3%，Macro-F1 0.1066，相关未定义。','',
            '## 配对变化与控制实验','',
            '固定 OOF 预测，按数据集分层配对抽题 1,000 次，报告种子平均相关之差及 95% 百分位区间。区间不含重新训练的不确定性。','',
            '|条件|训练范围|L1 增量|L6 增量|终点 L6−L1|','|---|---|---|---|---|']
    for v,s,t in [('main','all','五组'),('main','expandable','五组训练，四组验证'),('four','expandable','四组等比例'),('scaled','all','固定相对正则')]:
        start,end=(640,1640) if v=='four' else (800,1800)
        diff=[interval(v,s,f'{m} {end}-{start}') for m in methods]+[interval(v,s,f'L6-L1 {end}')]
        lines.append(f'|{t}|{start}→{end}|'+ '|'.join(diff)+'|')
    for m in methods:
        r=data.query("variant=='main' and subset=='all' and fold=='pooled' and n>=800 and method==@m").sort_values('n')
        inc=int((r.rho_mean.diff()>0).sum())
        lines+=['',f'{m} 在五次扩量中有 {inc} 次上升，中间各点最大种子 SD 为 {r.rho_std.max():.4f}。端点增量与该 SD 的比较仅作描述。']
    lines+=['','## 数据集与标签变化','','|数据集|L1 800→1800|L6 800→1800|原 A 稳健零档|新增 A 稳健零档|','|---|---|---|---|---|']
    for d in ['nq','triviaqa','hotpotqa','musique','frames','expandable']:
        vals=[f'{get(800,m,subset=d).rho_mean:.4f} → {get(1800,m,subset=d).rho_mean:.4f}' for m in methods]
        for pool in ['original','new']:
            l=labels[(labels.pool==pool)&(labels.subset==d)&(labels.label=='A')]
            vals.append('—' if l.empty else f"{l.k0.iloc[0]/l['count'].iloc[0]:.1%}")
        lines.append('|'+d+'|'+'|'.join(vals)+'|')
    lines+=['','各集只有 200 题，组内排序为探索性结果。FRAMES 训练占比由 20% 降至 8.9%，应对照四组等比例曲线。固定正则将原目标的平方范数项乘以 N/800。完整分布见 labels.csv 和 summary.csv。']
    for m in methods:
        def sign(v,s,k):
            r=ci[(ci.variant==v)&(ci.subset==s)&(ci.comparison==k)].iloc[0]
            return '正向' if r.low>0 else '负向' if r.high<0 else '区间含零'
        lines+=['',f"{m} 的扩量证据在主实验为{sign('main','all',m+' 1800-800')}，四组等比例为{sign('four','expandable',m+' 1640-640')}，固定相对正则为{sign('scaled','all',m+' 1800-800')}。"]
    lines+=['',f"终点 L6 相对 L1 的差异为{sign('main','all','L6-L1 1800')}。论文可报告上述固定验证池的效应、区间和预测集中程度。尚无独立测试或端到端收益证据，不据此直接扩至 4,000 或 8,000 题。"]
    tmp=OUT/'REPORT.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(OUT/'REPORT.md')


if __name__=='__main__':
    main()
