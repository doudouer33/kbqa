"""CPU-only training. Run from the repository root with a fresh destination."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from ..epsilon_sensitivity import run as ref
from ..multitask.verify import coverage
from ...labels.budget import K, robust, bootstrap, lower_bound
from .model import sensitivity, weights, normalize, fit

ETA = [0., .05, .1, .2, .3, .5, .75, 1.]
HISTORY = ref.OUT.parent
MULTI = HISTORY/'multitask'
EPS = HISTORY/'epsilon_sensitivity'


def prepare(out):
    ref.DEST = out
    a, x = ref.data(True)
    blocks, b, output, status = ref.observed(a)
    coverage(out)
    obs = np.concatenate(blocks)
    assert x.shape == (2000,1024) and np.allclose(np.linalg.norm(x,axis=1),1)
    assert np.array_equal(robust(obs), a['A']) and np.array_equal(robust(b), a['B'])
    assert np.array_equal(np.concatenate([bootstrap(z) for z in blocks]), a['soft'])
    keys = np.vstack([a['keys'], np.load(ref.WORK/'labels.npz')['keys']])
    historical = dict(np.load(MULTI/'data.npz'))
    for name, value in dict(keys=keys, fold=a['fold'], output=output, status=status,
                            acc=a['acc'], cost=a['tokens']).items():
        np.testing.assert_array_equal(value, historical[name])
    samples = []
    for pool, arr, tag, label in [('train',obs,'kind',a['A']), ('validation',b,'kb',a['B']),
                                  ('original',a['acc'][:,:,None],'original',None)]:
        kind, s = sensitivity(arr)
        np.testing.assert_array_equal(kind, historical[tag])
        df = pd.DataFrame(keys[:len(arr)], columns=['dataset','split','qid'])
        df['pool'], df['fold'], df['kind'], df['s'] = pool, a['fold'][:len(arr)], kind, s
        if label is not None:
            assert np.array_equal(label>0, kind=='D')
            df['label'] = K[label]
        for k, col in zip(K, arr.mean(-1).T):
            df[f'acc{k}'] = col
        samples.append(df)
        print(pool, df.kind.value_counts().sort_index().to_dict(), flush=True)
    pd.concat(samples).to_csv(out/'samples.csv', index=False)
    splits = []
    for fold in range(5):
        t, v = np.flatnonzero(a['fold']!=fold), np.flatnonzero(a['fold']==fold)
        assert len(t)==1800 and len(v)==200 and (v<1000).all() and (t>=1000).sum()==1000
        for seed in range(42,47):
            train, valid = ref.split(a['dataset'],a['fold'],fold,seed,False)
            assert np.array_equal(np.sort(train),t) and np.array_equal(valid,v)
        splits.append((t,v))
    path = out/'config.json'
    cfg = json.loads(path.read_text())
    for p in [MULTI/'data.npz',MULTI/'metrics_mean.csv',EPS/'lookup.csv',EPS/'models.csv',
              ref.WORK/'reader/predictions.jsonl',ref.WORK/'labels.npz']:
        cfg['inputs'][str(p)] = ref.sha(p)
    cfg.update(eta=ETA, primary=.1, train_epsilon=.1, eval_epsilon=.1, paired=2000,
               optimizer='L-BFGS-B', maxiter=2000, ftol=1e-11, min_gap=1e-6, positive=2,
               regularizer='0.5 * ||w||^2', normalization='fold mean one',
               models=['E0','E1','E2','E3'])
    path.write_text(json.dumps(cfg,indent=2)+'\n')
    return a, x, splits, samples, bootstrap(b), lower_bound(b), output, status


def weight_stats(meta, df, raw):
    w = normalize(raw)
    row = dict(**meta,n=len(w),ess=raw.sum()**2/(raw@raw),raw=raw.sum(),normalized=w.sum(),
               min_weight=w.min(),max_weight=w.max())
    for kind in 'ABCD':
        mask = df.kind.values==kind
        row['raw_'+kind], row['normalized_'+kind] = raw[mask].sum(), w[mask].sum()
    for k in K:
        mask = df.label.values==k
        row[f'before{k}'], row[f'share{k}'] = mask.mean(), w[mask].sum()/len(w)
    return row


def main(out):
    if not __debug__:
        raise RuntimeError('Assertions required')
    out.mkdir(parents=True, exist_ok=False)
    (out/'.gitignore').write_text('samples.csv\npredictions.csv.gz\n')
    a,x,splits,(train,val,original),soft_b,lower,output,status = prepare(out)
    ok = lower >= lower.max(1, keepdims=True)-.1
    old = pd.read_csv(EPS/'lookup.csv',dtype={'qid':str})
    old = old[old.strategy=='L6 ε=0.1'].reset_index(drop=True)
    np.testing.assert_equal(old[['dataset','split','qid']].values, a['keys'])
    reference = pd.read_csv(EPS/'models.csv').set_index('model').loc['L6 ε=0.1']
    stats, folds, records, checks = [], [], [], []
    settings = [('E0',1.)]+[(m,e) for e in reversed(ETA) for m in ('E1','E2','E3')]
    for m,e in settings:
        meta = dict(model=m,eta=e)
        raw = weights(m,e,train.kind.values,train.s.values)
        stats.append(weight_stats(dict(**meta,fold='pool'),train,raw))
        oof = np.full((1000,5),np.nan)
        probs = np.empty((1000,8))
        for i,(t,v) in enumerate(splits):
            info = dict(**meta,fold=i)
            stats.append(weight_stats(info,train.iloc[t],raw[t]))
            w = normalize(raw[t])
            args = x[t], a['A'][t], a['soft'][t]
            fit_result = fit(*args,w)
            z = fit_result.x
            if e==1:
                if m=='E0':
                    splits_ref = ref.fit(*args,1)
                    np.testing.assert_array_equal(z,splits_ref)
                else:
                    np.testing.assert_array_equal(z,baseline[i])
            if m=='E0':
                if i==0:
                    baseline = []
                baseline.append(z)
            tr = ref.evaluate(a,x,t,z,'L6',True,soft_b)
            oof[v] = ref.evaluate(a,x,v,z,'L6',False,soft_b)
            p = expit(oof[v,:1]-z[-7:].cumsum())
            probs[v] = -np.diff(np.pad(p,((0,0),(1,1)),constant_values=(1,0)),axis=1)
            for part, values in [('train',tr),('validation',oof[v])]:
                row = dict(**info,split=part,**ref.summarize(values))
                if part=='train':
                    row.update(weighted_loss=w@tr[:,3]/len(w),objective=fit_result.fun,
                               penalty=.5*z[:-7]@z[:-7],iterations=fit_result.nit,
                               success=fit_result.success,message=fit_result.message)
                folds.append(row)
        assert np.isfinite(oof).all() and (probs>=0).all() and np.allclose(probs.sum(1),1)
        pred = oof[:,1].astype(int)
        pos = ref.I,pred
        r = val[['dataset','split','qid','fold','kind','s','label']].copy()
        r['model'],r['eta'],r['original'] = m,e,original.kind
        r['score'],r['k'],r['accept'] = oof[:,0],K[pred],ok[pos]
        r['acc'],r['input'],r['output'],r['status'] = a['acc'][pos],a['tokens'][pos],output[pos],status[pos]
        r['need'] = 1-probs[:,0]
        for k, col in zip(K,probs.T):
            r[f'p{k}'] = col
        if e==1:
            diff = abs(old.score-r.score).max()
            assert diff<1e-8
            for col in ['fold','k','acc','input','output','status','accept']:
                np.testing.assert_array_equal(r[col], old['accept_0.1' if col=='accept' else col])
            d = ref.summarize(oof)
            for k,name in [('rho','val_rho'),('exact','exact'),('macro_f1','macro_f1'),
                           ('pred_0','zero'),('loss','val_loss'),('within_one','within_one')]:
                assert abs(d[k]-reference[name])<1e-8
            checks.append(dict(**meta,max_score_diff=diff,exact=d['exact'],macro=d['macro_f1'],
                               rho=d['rho'],zero=d['pred_0'],accept=r.accept.mean(),
                               acc=r.acc.mean(),input=r.input.mean()))
        records.append(r)
        print(m,e,ref.summarize(oof)['rho'],r.acc.mean(),r.input.mean(),flush=True)
    for name,rows in [('weights',stats),('folds',folds),('checks',checks)]:
        pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    pd.concat(records).to_csv(out/'predictions.csv.gz',index=False)


if __name__=='__main__':
    main(Path(sys.argv[1]))
