"""Descriptive OOF diagnostics only. No model or gate selection."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit, expit
from scipy.optimize import minimize
from scipy.stats import rankdata


def auc(y, s):
    n = y.sum()
    return (rankdata(s)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))


def calibration(y, p):
    # In-sample calibration slope/intercept describe the frozen scores.
    z = logit(p)
    def loss(theta):
        l = theta[0]+theta[1]*z
        return (np.logaddexp(0,l)-y*l).sum()
    a,b = minimize(loss,[0.,1.],method='BFGS').x
    bins = np.array_split(p.argsort(),10)
    stats = dict(auc=auc(y,p),rate=y.mean(),mean=p.mean(),sd=p.std(),
                 brier=np.mean((p-y)**2),constant=y.var(),intercept=a,slope=b,
                 ece=sum(abs((p[i]-y[i]).sum()) for i in bins)/len(p))
    return stats,expit(a+b*z)


def main(out):
    f = pd.read_csv(out/'predictions.csv',dtype={'qid':str})
    assert len(f)==5000 and not f.duplicated(['dataset','split','qid','seed']).any()
    pairs, cal, groups, ds, corr, estimates = [], [], [], [], [], []
    data = np.load(out/"data.npz")
    print(pd.crosstab(data["kind"][:1000],data["kb"]))
    for tau in [.2,.3,.4,.5]:
        print(tau,"recall, pooled precision",f[f.B_type=="D"].need.ge(tau).mean(),(f[f.need>=tau].B_type=="D").mean())
    for seed,g in f.groupby('seed'):
        k = g.B_type.to_numpy()
        d = k=='D'
        miss = np.isin(k,['A','D'])
        c,r,p = (g[col].to_numpy() for col in ('closed','retrievable','need'))
        assert np.allclose(p,(1-c)*r)
        for name,y,s in [('closed',~miss,c),('retrievable',d[miss],r[miss]),('need',d,p)]:
            vals,_ = calibration(y,s)
            cal.append(dict(seed=seed,task=name,**vals))
        a,b = cal[-3:-1]
        adjusted = expit(-a['intercept']-a['slope']*logit(c))*expit(b['intercept']+b['slope']*logit(r))
        for label in 'ABCD':
            i = k==label
            groups.append(dict(seed=seed,kind=label,n=i.sum(),closed=c[i].mean(),
                               retrievable=r[i].mean(),need=p[i].mean()))
        by_dataset = g.dataset.to_numpy()
        for dataset in np.unique(by_dataset):
            i = by_dataset==dataset
            j = i & miss
            ds.append(dict(seed=seed,score="closed_task",dataset=dataset,auc=auc(~miss[i],c[i]),rate=(~miss[i]).mean(),mean=c[i].mean()))
            ds.append(dict(seed=seed,score="retrievable_task",dataset=dataset,auc=auc(d[j],r[j]),rate=d[j].mean(),mean=r[j].mean()))
        for label,i in [('all',np.ones(len(k),bool)),('AD',miss)]:
            corr.append(dict(seed=seed,scope=label,pearson=np.corrcoef(c[i],r[i])[0,1],
                             log_corr=np.corrcoef(np.log1p(-c[i]),np.log(r[i]))[0,1]))
        for name,s in [('miss',1-c),('retrievable',r),('need',p),('refit_diagnostic',adjusted)]:
            for neg in ['A','B','C','BC','ABC']:
                i = d | np.isin(k,list(neg))
                pairs.append(dict(seed=seed,score=name,negative=neg,auc=auc(d[i],s[i])))
            for dataset in np.unique(by_dataset):
                i = by_dataset==dataset
                ds.append(dict(seed=seed,score=name,dataset=dataset,auc=auc(d[i],s[i]),
                               rate=d[i].mean(),mean=s[i].mean()))
        # Paired question bootstrap, same resamples for every seed.
        rng = np.random.default_rng(42)
        boot = []
        for _ in range(20):
            ix = rng.integers(0,len(k),(100,len(k)))
            y = d[ix]
            n = y.sum(1)
            rank = rankdata(p[ix],axis=1)
            boot.extend(((rank*y).sum(1)-n*(n+1)/2)/(n*(len(k)-n)))
        estimates.append(boot)
    for name,rows,keys in [('pairs',pairs,['score','negative']),('calibration',cal,['task']),
                            ('groups',groups,['kind']),('datasets',ds,['score','dataset']),
                            ('correlations',corr,['scope'])]:
        df = pd.DataFrame(rows)
        df.to_csv(out/f'need_{name}.csv',index=False)
        print(df.drop(columns='seed').groupby(keys).mean().round(5).to_string())
    print('need AUROC 95% percentile CI',np.quantile(np.mean(estimates,axis=0),[.025,.975]))


if __name__=='__main__':
    main(Path(sys.argv[1]))
