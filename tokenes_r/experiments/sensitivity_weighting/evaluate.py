"""Offline evaluation of unweighted OOF decisions."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from ..multitask.report import ordinal
from .run import MULTI, K
from .paired import matched, paired


def distribution(out):
    samples = pd.read_csv(out/'samples.csv')
    rows, by_k = [], []
    for pool, f in samples.groupby('pool'):
        for ds,g in [('all',f), *f.groupby('dataset')]:
            for field, levels in [('kind','ABCD'),('s',np.arange(5)/4)]:
                for level in levels:
                    n = (g[field]==level).sum()
                    rows.append(dict(pool=pool,dataset=ds,field=field,value=level,
                                     count=n,share=n/len(g),mean_s=g.s.mean()))
            for k,z in g.groupby('label'):
                by_k.append(dict(pool=pool,dataset=ds,k=int(k),n=len(z),mean_s=z.s.mean()))
    pd.DataFrame(rows).to_csv(out/'distribution.csv',index=False)
    pd.DataFrame(by_k).to_csv(out/'s_by_label.csv',index=False)


def need_metrics(r):
    d = r.kind.values=='D'
    active = r.k.values>0
    tp = (d & active).sum()
    result = dict(auc=roc_auc_score(d,r.need),auprc=average_precision_score(d,r.need),
                  precision=tp/max(1,active.sum()),recall=tp/d.sum(),
                  f1=2*tp/(active.sum()+d.sum()))
    for group in ['A','BC','C']:
        mask = r.kind.isin(list(group)).values | d
        result['auc_D_'+group] = roc_auc_score(d[mask],r.need.values[mask])
    return result


def summary(r):
    y = np.searchsorted(K,r.label)
    p = np.searchsorted(K,r.k)
    return dict(n=len(r),labels=','.join(map(str,np.unique(r.label))),macro_classes=8,
                **ordinal(y,p,r.score.values),accept=r.accept.mean(),zero=(p==0).mean(),
                acc=r.acc.mean(),docs=r.k.mean(),input=r.input.mean(),output=r.output.mean(),
                total=r.input.mean()+r.output.mean())


def flips(r,closed):
    gain = (r.acc.values>closed).sum()
    harm = (r.acc.values<closed).sum()
    return dict(gain=gain,harm=harm,net=gain-harm,closed=closed.mean(),
                delta_closed=r.acc.mean()-closed.mean())


def classes(r,meta):
    y,p = np.searchsorted(K,r.label),np.searchsorted(K,r.k)
    matrix = np.bincount(8*y+p,minlength=64).reshape(8,8)
    for i,k in enumerate(K):
        n,m,tp = matrix[i].sum(),matrix[:,i].sum(),matrix[i,i]
        yield dict(**meta,k=k,support=n,predicted=m,precision=tp/max(1,m),
                   recall=tp/max(1,n),f1=2*tp/max(1,m+n),
                   **{f'pred{j}':v for j,v in zip(K,matrix[i])})


def main(out):
    distribution(out)
    folds = pd.read_csv(out/'folds.csv')
    cols = ['exact','macro_f1','rho','within_one','pred_0','loss','weighted_loss','objective']
    means = folds.groupby(['model','eta','split'])[cols].mean()
    means.to_csv(out/'generalization.csv')
    data = dict(np.load(MULTI/'data.npz'))
    pred = pd.read_csv(out/'predictions.csv.gz',dtype={'qid':str},float_precision='round_trip')
    base = pred[pred.model=='E0'].reset_index(drop=True)
    hist = pd.read_csv(MULTI/'metrics_mean.csv')
    hist = hist[hist.model.isin([f'k{k}' for k in K]+['L1','L6','MLP','MTL'])]
    hist.to_csv(out/'references.csv',index=False)
    metrics,subsets,types,matrix,primary = [],[],[],[],{}
    for (model,eta),r in pred.groupby(['model','eta']):
        r = r.reset_index(drop=True)
        meta = dict(model=model,eta=eta)
        np.testing.assert_equal(r[['dataset','split','qid']].values,data['keys'][:1000])
        if model=='E0' or eta==.1:
            primary[model] = r
        matrix.extend(classes(r,meta))
        for ds,g in [('all',r),*r.groupby('dataset')]:
            ix = g.index
            c,q = [data[key][ix].mean(0) for key in ['cost','acc']]
            b = base.loc[ix]
            mix = matched(c,q,g.input.mean(),g.acc.mean(),b.input.mean(),b.acc.mean())
            metrics.append(dict(**meta,dataset=ds,**summary(g),**need_metrics(g),**mix,
                                **flips(g,data['acc'][ix,0]),
                                **{f'n{k}':(g.k==k).sum() for k in K}))
        masks = {'BCD':r.kind!='A','CD':r.kind.isin(['C','D']),'D':r.kind=='D'}
        masks.update({f'S={s:g}':r.s==s for s in sorted(r.s.unique())})
        for name,mask in masks.items():
            subsets.append(dict(**meta,subset=name,**summary(r[mask])))
        for group in ['kind','original']:
            for kind,g in r.groupby(group):
                b = base.loc[g.index]
                stats = summary(g)
                before = summary(b)
                types.append(dict(**meta,definition='B' if group=='kind' else 'original',kind=kind,
                                  **stats,**flips(g,data['acc'][g.index,0]),
                                  retrieved=(g.k>0).sum(),extra_tokens=g.input.sum()-b.input.sum(),
                                  delta_correct=g.acc.sum()-b.acc.sum(),
                                  **{'delta_'+k:stats[k]-before[k] for k in ['zero','docs','input','acc']}))
    metrics = pd.DataFrame(metrics)
    for name,rows in [('metrics',metrics),('subsets',subsets),('types',types),('confusion',matrix)]:
        pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    main_rows = metrics.query("dataset=='all' and (model=='E0' or eta==0.1)").set_index('model')
    cols = ['exact','macro','rho','accept','zero','input','output','acc','hull','gain','harm']
    np.testing.assert_allclose(main_rows.loc['E0',cols].astype(float),
        hist.query("dataset=='all' and model=='L6'")[cols].values[0])
    print(main_rows[['exact','macro','rho','zero','auc','recall','acc','input','fixed_gap','l6_gap']].to_string(),flush=True)
    paired(out,primary,data,main_rows)


if __name__=='__main__':
    main(Path(sys.argv[1]))
