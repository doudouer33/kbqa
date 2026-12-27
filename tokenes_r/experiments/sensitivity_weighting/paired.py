"""Question-paired OOF inference, rebuilding the cost comparators on each draw."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from ...baselines.budgets import hull


def matched(c,q,cost,acc,lc,la):
    path = hull(c,q)
    fixed = np.interp(cost,c[path],q[path])
    end = 0 if cost<=lc else -1
    t = (cost-lc)/(c[end]-lc) if cost!=lc else 0.
    assert 0 <= t <= 1+1e-10 and np.isclose(lc+t*(c[end]-lc),cost)
    l6 = la+t*(q[end]-la)
    return dict(hull=fixed,l6_mix=l6,l6_weight=1-t,fixed_gap=acc-fixed,l6_gap=acc-l6)


def estimates(r,indices,c,q,lc,la):
    acc = r.acc.values[indices].mean(1)
    inp = r.input.values[indices].mean(1)
    gaps = pd.DataFrame([matched(*args) for args in zip(c,q,inp,acc,lc,la)])
    blocks = []
    for ix in np.array_split(indices,41):
        y,p = r.label.values[ix],r.k.values[ix]
        macro = np.zeros(len(ix))
        for k in (0,1,2,4,8,16,32,64):
            a,b = y==k,p==k
            macro += 2*(a&b).sum(1)/np.maximum(a.sum(1)+b.sum(1),1)/8
        def standard(x):
            rank = rankdata(x,axis=1)
            return (rank-rank.mean(1,keepdims=True))/rank.std(1,keepdims=True)
        rho = (standard(y)*standard(r.score.values[ix])).mean(1)
        d = (r.kind=='D').to_numpy()[ix]
        n = d.sum(1)
        u = (rankdata(r.need.values[ix],axis=1)*d).sum(1)-n*(n+1)/2
        blocks.append(np.c_[macro,rho,u/(n*(d.shape[1]-n)),(d&(p>0)).sum(1)/n])
    df = pd.DataFrame(np.vstack(blocks),columns=['macro','rho','auc','recall'])
    return df.assign(acc=acc,input=inp,fixed_gap=gaps.fixed_gap,l6_gap=gaps.l6_gap)


def paired(out,main,data,metrics):
    i = np.arange(1000)
    indices = np.vstack([i,np.random.default_rng(42).choice(i,(2000,len(i)))])
    c,q = [data[key][indices].mean(1) for key in ['cost','acc']]
    lc,la = [main['E0'][key].values[indices].mean(1) for key in ['input','acc']]
    values = {m:estimates(r,indices,c,q,lc,la) for m,r in main.items()}
    rows = []
    for m,v in values.items():
        np.testing.assert_allclose(v.iloc[0],metrics.loc[m,v.columns].astype(float),atol=1e-10)
        if m=='E0':
            continue
        diff = v-values['E0']
        for name in diff:
            lo,hi = np.quantile(diff[name].values[1:],[.025,.975])
            rows.append(dict(model=m,reference='E0',metric=name,delta=diff[name][0],lo=lo,hi=hi))
        lo,hi = np.quantile(v.fixed_gap.values[1:],[.025,.975])
        rows.append(dict(model=m,reference='fixed hull',metric='acc',delta=v.fixed_gap[0],lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(out/'paired.csv',index=False)
