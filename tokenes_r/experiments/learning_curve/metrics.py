"""Fold, pooled OOF, and seed summaries. Losses exclude the weight penalty."""
import sys
import numpy as np
import pandas as pd
from scipy.special import expit, rel_entr
from scipy.stats import rankdata
from .check import WORK, OUT, K
from .train import experiments


def metrics(score,pred,y,loss,hard):
    counts=np.bincount(y,minlength=8)
    estimated=np.bincount(pred,minlength=8)
    tp=np.bincount(y[y==pred],minlength=8)
    rho=np.nan
    if np.ptp(score) and np.ptp(y):
        rho=np.corrcoef(rankdata(score),rankdata(y))[0,1]
    return dict(count=len(y),rho=rho,exact=(pred==y).mean(),within_one=(abs(pred-y)<=1).mean(),
                macro_f1=(2*tp/np.maximum(counts+estimated,1)).mean(),
                loss=loss.mean(),hard_loss=hard.mean(),
                **{f'pred_{k}':v/len(y) for k,v in zip(K,estimated)},
                **{f'true_{k}':v/len(y) for k,v in zip(K,counts)})


def evaluate(a,x,idx,params,method,train,soft_b):
    y=a['singleA' if method=='L1' else 'A'][idx] if train else a['B'][idx]
    score=x[idx]@params[:-7]
    logits=score[:,None]-params[-7:].cumsum()
    p=expit(logits)
    hard=np.where(y[:,None]>np.arange(7),2*np.logaddexp(0,-logits),np.logaddexp(0,logits)).sum(1)
    loss=hard
    if method=='L6':
        soft=(a['soft'] if train else soft_b)[idx]
        mass=-np.diff(np.pad(p,((0,0),(1,1)),constant_values=(1,0)),axis=1)
        loss=hard+rel_entr(soft,np.maximum(mass,1e-30)).sum(1)
    return np.column_stack((score,(p>.5).sum(1),y,loss,hard))


def report(full):
    from ..g2.train import rows, key
    from .check import CACHE, QUESTIONS, group, bootstrap
    # Independent B soft targets for validation loss only.
    ix={key(q):i for i,q in enumerate(rows(QUESTIONS))}
    y=np.zeros((1000,8,8))
    for r in rows(CACHE/'v6-judge-14b-003/mapping.jsonl'):
        y[ix[key(r)],list(K).index(r['k']),r['order_id']]=r['string_acc']
    soft_b=bootstrap(group(y,True))
    results=[]
    oof={}
    def emit(f,part,ds,values):
        masks={'all':np.ones(len(ds),bool), 'expandable':ds!='frames'}
        masks.update({d:ds==d for d in np.unique(ds)})
        for subset,mask in masks.items():
            scores,pred,target,loss,hard=values[mask].T
            args=dict(variant=v,seed=seed,fold=f,n=n,split=part,subset=subset)
            target=target.astype(int)
            results.append(dict(**args,method=m,**metrics(scores,pred.astype(int),target,loss,hard)))
            if part=='validation' and m=='L1':
                zero=np.zeros_like(target)
                blank=np.full(len(zero),np.nan)
                results.append(dict(**args,method='zero',**metrics(zero,zero,target,blank,blank)))
    for (v,seed,i,n,m),train,val,params,a,x in experiments(full):
        name=f'{v}_{seed}_{n}_{m}'
        ds=a['dataset']
        for part,idx in [('train',train),('validation',val)]:
            values=evaluate(a,x,idx,params,m,part=='train',soft_b)
            emit(str(i),part,ds[idx],values)
            if part=='validation':
                arr=oof.setdefault(name,np.full((1000,5),np.nan))
                assert np.isnan(arr[val]).all()
                arr[val]=values
                if i==4:
                    mask=ds[:1000]!='frames' if v=='four' else np.ones(1000,bool)
                    assert np.isfinite(arr[mask]).all()
                    emit('pooled','validation',ds[:1000][mask],arr[mask])
    np.savez_compressed(WORK/'oof.npz',**{k:v[:,0] for k,v in oof.items()})
    df=pd.DataFrame(results)
    by=['variant','n','method','split','subset']
    folds=df[df.fold!='pooled'].groupby(by+['seed'],as_index=False).mean(numeric_only=True)
    folds['fold']='mean'
    df=pd.concat([df,folds],ignore_index=True)
    df.to_csv(OUT/'metrics.csv',index=False,float_format='%.9g')
    summary=df.groupby(by+['fold'])[list(results[0])[7:]].agg(['mean','std'])
    summary.columns=['_'.join(col) for col in summary.columns]
    summary.to_csv(OUT/'summary.csv',float_format='%.9g')
    print(summary.reset_index().query("variant=='main' and subset=='all' and fold=='pooled'")[[
        'n','method','rho_mean','rho_std','exact_mean','macro_f1_mean','pred_0_mean']].to_string(index=False))


if __name__=='__main__':
    report('--full' in sys.argv)
