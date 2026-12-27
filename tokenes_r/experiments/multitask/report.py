"""Summarize frozen OOF decisions, without tuning on OOF."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .run import SEEDS, K, ref


def rho(y, z):
    if np.ptp(z) and np.ptp(y):
        return np.corrcoef(rankdata(y), rankdata(z))[0,1]
    return np.nan


def ordinal(y, p, s, start=0):
    tp = np.bincount(y[y==p], minlength=8)
    denom = np.bincount(y, minlength=8)+np.bincount(p, minlength=8)
    return dict(exact=(p==y).mean(), macro=(2*tp/np.maximum(1,denom))[start:].mean(),
                rho=rho(y,s), discrete=rho(y,p), near=(abs(y-p)<=1).mean())


def tasks(y, a):
    for task, mask, col, score in [('closed', y[:,0]>=0, 0, 2),
                                    ('retrievable', y[:,0]==0, 1, 3),
                                    ('need', y[:,0]>=0, 1, 4)]:
        truth = y[mask,col].astype(bool)
        s = a[mask,score]
        pred = s>=.5
        tp = (truth & pred).sum()
        yield dict(task=task,n=len(s),base=truth.mean(),accuracy=(truth==pred).mean(),
                   precision=tp/max(pred.sum(),1),recall=tp/max(truth.sum(),1),
                   f1=2*tp/max(pred.sum()+truth.sum(),1),
                   auc=roc_auc_score(truth,s) if np.ptp(truth.astype(int)) else np.nan,
                   ap=average_precision_score(truth,s) if truth.any() else np.nan)
    d = y[:,1]==1
    yield dict(task='budget',n=d.sum(),**ordinal(y[d,2].astype(int),a[d,5].astype(int),a[d,6],1))


def save(name, records, groups=None):
    frame = pd.DataFrame(records)
    frame.to_csv(out/f'{name}.csv',index=False)
    if groups:
        g = frame.drop(columns='seed').groupby(groups,sort=False)
        g.mean().to_csv(out/f'{name}_mean.csv')
        g.std().to_csv(out/f'{name}_sd.csv')
    return frame


def baseline():
    raw = pd.read_csv(ref.OUT/'../epsilon_sensitivity/lookup.csv',dtype={'qid':str})
    cache = np.load(ref.WORK/'oof.npz')
    models = {}
    for name, label in [('L1','L1'),('L6','L6 ε=0.1')]:
        f = raw[raw.strategy==label]
        p = np.searchsorted(K,f.k)
        s = cache[f'main_42_1800_{name}']
        assert np.array_equal(f[['dataset','split','qid']].to_numpy(),keys)
        assert np.array_equal(f.fold,fold) and np.allclose(f.score,s,atol=1e-12,rtol=0)
        assert np.array_equal(K[p],f.k) and np.array_equal(acc[I,p],f.acc)
        assert np.array_equal(cost[I,p],f.input) and np.array_equal(output[I,p],f.output)
        assert np.array_equal(f['B_0.1'],K[truth])
        models[name] = np.column_stack((s,p))
    return models


def audit():
    rows = []
    for label, typ, y, ds in [('A',data['kind'],data['y'],data['keys'][:,0]),
                              ('oldA',data['kind'][:1000],data['y'][:1000],keys[:,0]),
                              ('newA',data['kind'][1000:],data['y'][1000:],data['keys'][1000:,0]),
                              ('B',kind,yb,keys[:,0])]:
        for dataset in ['all',*np.unique(ds)]:
            for c in 'ABCD':
                group = y[(typ==c) & ((ds==dataset)|(dataset=='all'))]
                counts = np.bincount(group[:,2].astype(int),minlength=8)
                rows.append(dict(pool=label,dataset=dataset,type=c,n=len(group),
                                 soft_zero=(group[:,3]>0).sum(),zero_mass=group[:,3].sum(),
                                 fallback=((group[:,3]==1)&(group[:,1]==1)).sum(),
                                 **dict(zip(map(str,K),counts))))
    df = save('distribution',rows)
    df.query("dataset=='all'").pivot(index='pool',columns='type',values='n').plot.bar(rot=0)
    finish('distribution')
    pd.crosstab(kind,original,rownames=['B'],colnames=['original']).to_csv(out/'transition.csv')


def finish(name):
    plt.tight_layout()
    plt.savefig(out/f'{name}.png',dpi=150)
    plt.close()


def summarize():
    audit()
    base = baseline()
    results, sub, special, matrices, general, records = [], [], [], [], [], []
    scopes = {'all':I, **{d:I[keys[:,0]==d] for d in np.unique(keys[:,0])}}
    pooled = []
    for seed in SEEDS:
        models = {f'k{k}':np.full((1000,2),j) for j,k in enumerate(K)}
        models.update(base)
        for name, width in [('MLP',10),('MTL',14)]:
            a = np.full((1000,width),np.nan)
            for i in range(5):
                z = np.load(out/f'{seed}_{i}.npz')
                t,v = z['train'],z['valid']
                assert np.array_equal(v,I[fold==i]) and np.array_equal(t,np.where(data['fold']!=i)[0])
                assert len(z['inner'])==270 and set(z['inner'])<=set(t)
                a[v] = z[name]
                for part, values, y in [('train',z[name+'_train'],data['y'][t]),('outer',a[v],yb[v])]:
                    meta = dict(seed=seed,fold=i,part=part,model=name)
                    general.append(dict(**meta,task='overall',**ordinal(y[:,2].astype(int),
                                        values[:,1].astype(int),values[:,0])))
                    if name=='MTL':
                        general.extend(dict(**meta,**r) for r in tasks(y,values))
            assert np.isfinite(a).all()
            models[name] = a
        assert np.array_equal(a[:,1],a[:,5]*(a[:,4]>=.5))
        for j in range(1,10):
            models[f't{j}'] = np.c_[a[:,0],a[:,5]*(a[:,4]>=j/10)]
        for dataset, ix in scopes.items():
            sub.extend(dict(seed=seed,dataset=dataset,**r) for r in tasks(yb[ix],a[ix]))
        rec = pd.DataFrame(keys,columns=['dataset','split','qid'])
        rec['seed'], rec['fold'], rec['B_type'], rec['original_type'] = seed,fold,kind,original
        rec['target_k'] = K[truth]
        for j,col in enumerate(['score','index','closed','retrievable','need','positive_index',
                                'positive_score',*[f'p{k}' for k in K[1:]]]):
            rec[col] = a[:,j]
        for name,m in models.items():
            p,s = m[:,1].astype(int),m[:,0]
            rec[name] = K[p]
            ans, inp, gen = acc[I,p],cost[I,p],output[I,p]
            for ds, ix in scopes.items():
                c,q = cost[ix].mean(0),acc[ix].mean(0)
                target = inp[ix].mean()
                w = ref.match(ref.FIXED[ref.hull(c,q)],cost[ix],target)
                l = base['L6'][ix,1].astype(int)
                lc,la = cost[ix,l].mean(),acc[ix,l].mean()
                end = 0 if target<=lc else 7
                ratio = (target-lc)/(c[end]-lc) if c[end]!=lc else 0
                assert np.isclose(w@c,target) and -1e-7<=ratio<=1.000001
                results.append(dict(seed=seed,model=name,dataset=ds,n=len(ix),
                    **ordinal(truth[ix],p[ix],s[ix]),accept=ok[ix,p[ix]].mean(),
                    zero=(p[ix]==0).mean(),acc=ans[ix].mean(),docs=K[p[ix]].mean(),
                    input=target,output=gen[ix].mean(),total=target+gen[ix].mean(),
                    hull=w@q,l6_mix=la+ratio*(q[end]-la),l6_weight=1-ratio,
                    gain=(ans[ix]>acc[ix,0]).sum(),harm=(ans[ix]<acc[ix,0]).sum(),
                    **{f'n{k}':(p[ix]==j).sum() for j,k in enumerate(K)}))
            for definition, types in [('B',kind),('original',original)]:
                for c in 'ABCD':
                    ix = types==c
                    diff = ans[ix]-acc[ix,0]
                    special.append(dict(seed=seed,model=name,definition=definition,type=c,n=ix.sum(),
                        zero=(p[ix]==0).mean(),docs=K[p[ix]].mean(),input=inp[ix].mean(),
                        acc=ans[ix].mean(),delta=diff.mean(),gain=(diff>0).sum(),harm=(diff<0).sum(),
                        **{f'n{k}':(p[ix]==j).sum() for j,k in enumerate(K)}))
            for j,row in enumerate(confusion_matrix(truth,p,labels=np.arange(8))):
                matrices.append(dict(seed=seed,model=name,true_k=K[j],**dict(zip(map(str,K),row))))
        records.append(rec)
        pooled.append({k:(v[:,1].astype(int),v[:,0]) for k,v in models.items() if k in ('L6','MLP','MTL')})
    save('predictions',pd.concat(records,ignore_index=True))
    save('metrics',results,['dataset','model'])
    save('tasks',sub,['dataset','task'])
    save('types',special,['definition','type','model'])
    save('confusion',matrices,['model','true_k'])
    g = save('generalization',general)
    save('gap',g.groupby(['seed','part','model','task'],as_index=False).mean(numeric_only=True).drop(columns='fold'),
         ['part','model','task'])
    return pooled


def paired(pooled):
    rng = np.random.default_rng(42)
    indices = np.vstack([I,rng.choice(I,(2000,len(I)))])
    def estimates(p,s):
        rows = []
        for ix in np.array_split(indices,41):
            y, pred = truth[ix],p[ix]
            f = np.zeros(len(ix))
            for j in range(8):
                u,v = y==j,pred==j
                f += 2*(u&v).sum(1)/np.maximum(1,u.sum(1)+v.sum(1))/8
            def standard(a):
                r = rankdata(a,axis=1)
                return (r-r.mean(1,keepdims=True))/r.std(1,keepdims=True)
            r = (standard(y)*standard(s[ix])).mean(1)
            d = y>0
            c = kind[ix]=='C'
            ans = acc[ix,pred]
            rows.append(np.c_[(y==pred).mean(1),f,r,ans.mean(1),cost[ix,pred].mean(1),
                              ((pred>0)&d).sum(1)/d.sum(1),((ans==0)&c).sum(1)/c.sum(1)])
        return np.vstack(rows)
    values = {m:np.mean([estimates(*z[m]) for z in pooled[:1 if m=='L6' else 5]],axis=0)
              for m in pooled[0]}
    results = []
    for m,b in [('MTL','L6'),('MTL','MLP'),('MLP','L6')]:
        diff = values[m]-values[b]
        for name,col in zip(['exact','macro','rho','acc','input','D_recall','C_harm'],diff.T):
            lo,hi = np.quantile(col[1:],[.025,.975])
            results.append(dict(model=m,reference=b,metric=name,delta=col[0],lo=lo,hi=hi))
    save('paired',results)


def plots():
    loss = pd.read_csv(out/'loss.csv')
    fig,axes = plt.subplots(2,3,figsize=(12,6))
    for ax,(model,col) in zip(axes.flat,[('MLP','budget'),('MTL','total'),('MTL','closed'),
                                         ('MTL','retrievable'),('MTL','budget')]):
        for part,g in loss[loss.model==model].groupby('part'):
            for _,h in g.groupby(['seed','fold']):
                ax.plot(h.epoch,h[col],alpha=.1,color='C0' if part=='train' else 'C1')
            ax.plot(g.groupby('epoch')[col].mean(),label=part,color='C0' if part=='train' else 'C1')
        ax.set_title(model+' '+col)
        ax.legend()
    axes.flat[-1].axis('off')
    finish('loss')
    mats = pd.read_csv(out/'confusion_mean.csv')
    fig,axes = plt.subplots(1,4,figsize=(16,4))
    for ax,m in zip(axes,['L1','L6','MLP','MTL']):
        mat = mats[mats.model==m].iloc[:,2:].to_numpy()
        ax.imshow(np.log1p(mat),cmap='Blues',vmin=0,vmax=7)
        ax.set(xticks=range(8),xticklabels=K,yticks=range(8),yticklabels=K,title=m,
               xlabel='Predicted k',ylabel='True k')
        for (i,j),v in np.ndenumerate(mat):
            ax.text(j,i,f'{v:g}',ha='center',va='center',fontsize=8,color='white' if v>40 else 'black')
    finish('confusion')
    tasks_df = pd.read_csv(out/'tasks_mean.csv').query("dataset=='all'").set_index('task')
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    tasks_df.iloc[:3][['base','auc','ap','f1']].plot.bar(ax=axes[0],rot=0)
    tasks_df.loc['budget',['exact','macro','rho','near']].plot.bar(ax=axes[1],rot=0,title='D only')
    finish('tasks')
    means = pd.read_csv(out/'metrics_mean.csv').query("dataset=='all'").set_index('model')
    curve = means.loc[[f't{i}' for i in range(1,10)]].copy()
    curve.index = np.arange(1,10)/10
    curve.index.name = 'tau'
    fig,axes = plt.subplots(1,3,figsize=(12,4))
    for ax,cols in zip(axes,[['zero','exact','macro'],['acc','hull','l6_mix'],['input']]):
        curve[cols].plot(ax=ax,marker='o')
        ax.axvline(.5,color='gray',ls=':')
    finish('threshold')
    fixed = means.loc[[f'k{k}' for k in K]]
    path = ref.hull(fixed.input.to_numpy(),fixed.acc.to_numpy())
    fig,axes = plt.subplots(1,2,figsize=(12,5))
    for ax in axes:
        ax.scatter(fixed.input,fixed.acc,label='Fixed')
        ax.plot(fixed.input.iloc[path],fixed.acc.iloc[path],ls='--',label='Fixed hull')
        ax.plot(curve.input,curve.acc,'o-',label='MTL sweep')
        for m in ['L1','L6','MLP','MTL']:
            ax.scatter(means.loc[m,'input'],means.loc[m,'acc'],s=90,marker='X',label=m)
        ax.set(xlabel='Input tokens',ylabel='Original String Acc')
    axes[0].legend()
    axes[1].set(xlim=(90,450),ylim=(.29,.35))
    finish('cost')


if __name__ == '__main__':
    out = Path(sys.argv[1])
    data = dict(np.load(out/'data.npz'))
    I = np.arange(1000)
    keys,fold = data['keys'][I],data['fold'][I]
    yb,kind,original = data['yb'],data['kb'],data['original']
    truth = yb[:,2].astype(int)
    acc,cost,output,ok = (data[k] for k in ['acc','cost','output','ok'])
    pooled = summarize()
    plots()
    paired(pooled)
