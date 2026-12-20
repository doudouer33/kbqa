"""Paired, dataset-stratified question resampling with fixed OOF scores."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .check import OUT, WORK, original, K


def unit_rank(a):
    x=rankdata(a,axis=1)
    x-=x.mean(axis=1,keepdims=True)
    return x/np.linalg.norm(x,axis=1,keepdims=True)


def main():
    a,_=original()
    ds=a['dataset']
    results=[]
    scores=np.load(WORK/'oof.npz')
    full='main_42_1800_L6' in scores
    for variant,subset in [('main','all'),('main','expandable'),('four','expandable'),('scaled','all')]:
        mask=ds!='frames' if subset=='expandable' else np.ones(len(ds),bool)
        rng=np.random.default_rng(42)
        strata=[np.flatnonzero(ds==d) for d in np.unique(ds[mask])]
        samples=np.column_stack([rng.choice(g,(1000,len(g))) for g in strata])
        ids=np.vstack((np.flatnonzero(mask),samples))
        target=unit_rank(a['B'][ids])
        base=640 if variant=='four' else 800
        end=(1640 if variant=='four' else 1800) if full else base
        rho={}
        for n in sorted({100,base,end}):
            for m in ('L1','L6'):
                runs=[scores[f'{variant}_{s}_{n}_{m}'] for s in range(42,47)]
                if all(np.array_equal(r,runs[0],equal_nan=True) for r in runs):
                    runs=runs[:1]
                rho[m,n]=np.mean([(unit_rank(r[ids])*target).sum(1) for r in runs],axis=0)
        def add(label,values):
            lo,hi=np.quantile(values[1:],[.025,.975])
            results.append(dict(variant=variant,subset=subset,comparison=label,
                                estimate=values[0],low=lo,high=hi))
        for m in ['L1','L6']:
            add(f'{m} {end}',rho[m,end])
            for n in sorted({100,base}-{end}):
                add(f'{m} {end}-{n}',rho[m,end]-rho[m,n])
        for n in sorted({base,end}):
            add(f'L6-L1 {n}',rho['L6',n]-rho['L1',n])
        if full:
            add('L6-L1 change',(rho['L6',end]-rho['L1',end])-(rho['L6',base]-rho['L1',base]))
    pd.DataFrame(results).to_csv(OUT/'bootstrap.csv',index=False)
    groups=[]
    for pool,source,labels in [('original',a,['singleA','A','B'])]+(
            [('new',np.load(WORK/'labels.npz'),['singleA','A'])] if full else []):
        data=source['keys'][:,0]
        for d in ['all','expandable',*np.unique(data)]:
            mask={'all':np.ones(len(data),bool),'expandable':data!='frames'}.get(d,data==d)
            for lab in labels:
                counts=np.bincount(source[lab][mask],minlength=8)
                groups.append(dict(pool=pool,subset=d,label=lab,count=mask.sum(),
                                   **{f'k{k}':v for k,v in zip(K,counts)}))
    pd.DataFrame(groups).to_csv(OUT/'labels.csv',index=False)


if __name__=='__main__':
    main()
