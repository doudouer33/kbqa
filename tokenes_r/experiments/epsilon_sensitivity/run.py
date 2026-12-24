"""Offline, fixed N=1800. No cached model is loaded."""
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from ...baselines.budgets import FIXED, hull, match
from ...labels.budget import K, bootstrap, group, lower_bound, robust
from ..g2.train import check, key, rows, sha
from ..learning_curve.check import CACHE, OLD, OUT, QUESTIONS, WORK
from ..learning_curve.metrics import evaluate, metrics
from ..learning_curve.train import data, fit, split

EPS = (0., .1, .2)
MODEL = {'L1': None, **{f'L6 ε={e:g}': e for e in EPS}}
I = np.arange(1000)
DEST = Path(sys.argv[1]) if __name__ == '__main__' and len(sys.argv)>1 else OUT.parent/'epsilon_sensitivity'


def save(name, records):
    frame = pd.DataFrame(records)
    frame.to_csv(DEST/f'{name}.csv', index=False)
    return frame


def observed(a):
    index = {tuple(q): i for i, q in enumerate(a['keys'])}
    pred = QUESTIONS.parent/'predictions.jsonl'
    mapping = CACHE/'v6-judge-14b-003/mapping.jsonl'
    meta = json.loads((OLD/'run1/manifest.json').read_text())
    paths = [pred, mapping, WORK/'observed.npz', WORK/'features.npz', OLD/'run1/String.npz',
             OLD/'features.npz', WORK/'oof.npz', OUT/'summary.csv']
    hashes = {str(p): sha(p) for p in paths}
    for p in (pred, mapping):
        check(hashes[str(p)] == meta['inputs'][str(p)], str(p))
    config = dict(inputs=hashes, python=platform.python_version(), numpy=np.__version__,
                  scipy=scipy.__version__, pandas=pd.__version__, k=K.tolist(), beta=.5,
                  bootstrap=200, seed=42, seeds_checked=list(range(42,47)), delta=.5,
                  train_epsilon=EPS, eval_epsilon=EPS, reference=.1, n=1800, folds=5,
                  metric='String Acc', optimizer='learning_curve.train.fit scale=1',
                  features='frozen BGE-M3 CLS L2', reader='14b reader-en-v6 order_id=0')
    (DEST/'config.json').write_text(json.dumps(config, indent=2))
    y = np.zeros((1000,8,8))
    pending = {(i,j,o) for i in I for j,n in enumerate([1,1,2,8,8,8,8,8]) for o in range(n)}
    for r in rows(mapping):
        pos = index[key(r)], list(K).index(r['k']), r['order_id']
        pending.remove(pos)
        check(r['reader']=='14b' and r['string_acc'] in (0,1), pos)
        y[pos] = r['string_acc']
    check(not pending and np.array_equal(y[:,:,0],a['acc']), 'mapping')
    output = np.full((1000,8), -1)
    status = np.empty(output.shape, object)
    for r in rows(pred):
        if r['reader']!='14b' or r['order_id']!=0:
            continue
        pos = index[key(r)], list(K).index(r['k'])
        check(output[pos]==-1 and r['original_ranks']==list(range(1,r['k']+1))
              and r['acc']==a['acc'][pos] and r['input_tokens']==a['tokens'][pos]
              and r['usage']['total_tokens']==r['input_tokens']+r['output_tokens'], pos)
        output[pos], status[pos] = r['output_tokens'], r['status']
    check((output>=0).all(), 'incomplete lookup')
    print(pd.Series(status.ravel()).value_counts(),flush=True)
    new = np.load(WORK/'observed.npz')
    check(np.array_equal(new['keys'],np.load(WORK/'labels.npz')['keys']), 'new keys')
    return [group(y), group(new['observed'])], group(y,True), output, status


def labels(blocks, b, a):
    sets, targets, stats = {}, {}, []
    for e in EPS:
        for name, obs in [('A',np.concatenate(blocks)),('B',b)]:
            lower = lower_bound(obs)
            ok = lower >= lower.max(1,keepdims=True)-e
            hard = robust(obs,e)
            check(np.array_equal(hard,ok.argmax(1)), 'hard')
            stats.append(dict(group=name,epsilon=e,n=len(obs),
                              **dict(zip(map(str,K),np.bincount(hard,minlength=8))),
                              size=ok.sum(1).mean(),all_k=ok.all(1).mean()))
            if name=='B':
                sets[e] = ok
        targets[e] = (np.concatenate([robust(t,e) for t in blocks]),
                      np.concatenate([bootstrap(t,e) for t in blocks]))
    save('labels',stats)
    check(all(np.array_equal(u,v) for u,v in zip(targets[0],targets[.1]))
          and np.array_equal(sets[0],sets[.1]), "discrete support")
    for target, ref in zip((*targets[.1],sets[.1].argmax(1)),('A','soft','B')):
        check(np.array_equal(target,a[ref]),ref)
    return targets, sets, bootstrap(b,.1)


def summarize(values):
    score,pred,y,loss,hard = values.T
    return metrics(score,pred.astype(int),y.astype(int),loss,hard)


def train(a,x,targets,soft_b):
    reference = np.load(WORK/'oof.npz')
    old = pd.read_csv(OUT/'summary.csv').query("variant=='main' and n==1800 and subset=='all'")
    parts, results, checks, predictions = [], [], [], {}
    for model,e in MODEL.items():
        method = model[:2]
        inputs = a if e is None else dict(a,A=targets[e][0],soft=targets[e][1])
        oof = np.full((1000,5),np.nan)
        fold_stats = []
        for i in range(5):
            t,v = split(a['dataset'],a['fold'],i,42,False)
            t = np.sort(t)
            check(len(t)==1800 and len(v)==200 and np.array_equal(t,np.flatnonzero(a['fold']!=i)), 'split')
            for seed in range(43,47):
                other,val = split(a['dataset'],a['fold'],i,seed,False)
                check(np.array_equal(np.sort(other),t) and np.array_equal(val,v),'seed')
            h = inputs['singleA' if e is None else 'A'][t]
            params = fit(x[t],h,None if e is None else inputs['soft'][t],1)
            train_stats = summarize(evaluate(inputs,x,t,params,method,True,soft_b))
            fold_stats.append(train_stats)
            oof[v] = evaluate(inputs,x,v,params,method,False,soft_b)
            for part,stats in [('train',train_stats),('validation',summarize(oof[v]))]:
                parts.append(dict(model=model,fold=i,split=part,**stats))
        check(np.isfinite(oof).all(),'OOF')
        tr = pd.DataFrame(fold_stats).mean()
        va = summarize(oof)
        predictions[model] = oof
        results.append(dict(model=model,train_loss=tr.loss,val_loss=va['loss'],train_rho=tr.rho,
                            val_rho=va['rho'],exact=va['exact'],macro_f1=va['macro_f1'],
                            zero=va['pred_0'],within_one=va['within_one']))
        if e in (None,.1):
            diff = max(abs(oof[:,0]-reference[f'main_{s}_1800_{method}']).max() for s in range(42,47))
            for part,fold,stats in [('train','mean',tr),('validation','pooled',va)]:
                ref = old.query('method==@method and split==@part and fold==@fold').iloc[0]
                error = max(abs(ref[k+'_mean']-v) for k,v in stats.items())
                checks.append(dict(model=model,split=part,max_score_diff=diff,max_metric_diff=error))
                check(diff<1e-8 and error<1e-7,checks[-1])
        print(results[-1],flush=True)
    check(np.array_equal(predictions["L6 ε=0"],predictions["L6 ε=0.1"]), "OOF equality")
    save('folds',parts)
    save('models',results)
    save('checks',checks)
    return predictions


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    a,x = data(True)
    blocks,b,output,status = observed(a)
    targets,sets,soft_b = labels(blocks,b,a)
    predictions = train(a,x,targets,soft_b)
    deploy(a,sets,predictions,output,status,b)


def deploy(a,sets,predictions,output,status,b):
    ds, cost, acc = a['dataset'][:1000], a['tokens'], a['acc']
    policies = {f'Fixed k={k}': np.full(1000,j) for j,k in enumerate(K)}
    policies.update({m: arr[:,1].astype(int) for m,arr in predictions.items()})
    groups = {'all': I, **{d: np.flatnonzero(ds==d) for d in np.unique(ds)}}
    filters = {'all': np.ones(1000,bool), 'original': acc.any(1), 'B': b.any((1,2))}
    hits, performance, mixes, details = [], [], [], []
    for name,p in policies.items():
        pos = I,p
        answers,inputs,outputs = acc[pos],cost[pos],output[pos]
        record = pd.DataFrame(a['keys'],columns=['dataset','split','qid'])
        record['fold'] = a['fold'][:1000]
        record['strategy'] = name
        record['k'] = K[p]
        record['score'] = predictions[name][:,0] if name in predictions else np.nan
        record['acc'],record['input'],record['output'] = answers,inputs,outputs
        record['status'] = status[pos]
        record['all_wrong_original'] = ~filters['original']
        record['all_wrong_B'] = ~filters['B']
        for e,ok in sets.items():
            record[f'B_{e:g}'] = K[ok.argmax(1)]
            record[f'accept_{e:g}'] = ok[pos]
        details.append(record)
        for scope,mask in filters.items():
            hits.append(dict(scope=scope,strategy=name,n=mask.sum(),
                             **{f'e{e:g}':ok[pos][mask].mean() for e,ok in sets.items()}))
        for d,ix in groups.items():
            target = inputs[ix].mean()
            quality = answers[ix].mean()
            performance.append(dict(dataset=d,strategy=name,n=len(ix),acc=quality,
                                    docs=K[p[ix]].mean(),input=target,output=outputs[ix].mean(),
                                    total=(inputs[ix]+outputs[ix]).mean()))
            if name in predictions:
                c,q = cost[ix].mean(0),acc[ix].mean(0)
                weights = match(FIXED[hull(c,q)],cost[ix],target)
                check(abs(weights@c-target)<1e-7,'cost match')
                mixes.append(dict(dataset=d,strategy=name,input=target,model=quality,
                                  mixture=weights@q,gap_pp=100*(quality-weights@q),
                                  **dict(zip(map(str,K),weights))))
    save('lookup',pd.concat(details,ignore_index=True))
    save('accept',hits)
    save('performance',performance)
    save('mixture',mixes)


if __name__=='__main__':
    main()
