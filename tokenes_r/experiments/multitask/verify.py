"""Verify new observations against real terminal records and audit exported decisions."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .run import ref, K, SEEDS
from .report import ordinal


def coverage(out):
    path = ref.WORK/'reader/predictions.jsonl'
    assert ref.sha(path)==json.loads(path.with_name('summary.json').read_text())['sha256']
    block = np.load(ref.WORK/'observed.npz')
    index = {tuple(k):i for i,k in enumerate(block['keys'])}
    obs = block['observed']
    sizes = [1,1,2,4,4,4,4,4]
    pending = {(i,j,o) for i in range(len(index)) for j,n in enumerate(sizes) for o in range(n)}
    for r in ref.rows(path):
        pos = index[ref.key(r)],list(K).index(r['k']),r['order_id']
        pending.remove(pos)
        assert r['acc'] in (0,1) and obs[pos]==r['acc']
    assert not pending
    # ref.observed checks every old mapping key and the low-order overlap.
    pd.DataFrame(dict(k=K,old_all=[1,1,2,8,8,8,8,8],old_A=sizes,old_B=sizes,
                      new_A=sizes,new_B=[0]*8)).to_csv(out/'coverage.csv',index=False)


def check(out):
    data = dict(np.load(out/'data.npz'))
    p = pd.read_csv(out/'predictions.csv',dtype={'qid':str})
    assert len(p)==5000 and not p.duplicated(['dataset','split','qid','seed']).any()
    m = pd.read_csv(out/'metrics.csv').query("dataset=='all'").set_index(['seed','model'])
    y = data['yb'][:,2].astype(int)
    d = y>0
    records = []
    for seed in SEEDS:
        f = p[p.seed==seed]
        assert np.array_equal(f[['dataset','split','qid']].values,data['keys'][:1000])
        mass = f[[f'p{k}' for k in K[1:]]].values
        assert np.allclose(mass.sum(1),1) and (mass>=0).all()
        assert np.allclose((1-f.closed)*f.retrievable,f.need)
        assert np.allclose(f.need*(mass@np.arange(1,8)),f.score)
        assert np.array_equal(f.MTL,f.t5) and np.array_equal(f.MTL,np.where(f.need>=.5,K[f.positive_index.astype(int)],0))
        for model in m.loc[seed].index:
            idx = np.searchsorted(K,f[model])
            row = m.loc[(seed,model)]
            assert np.isclose((idx==y).mean(),row.exact)
            assert np.isclose(data['acc'][np.arange(len(y)),idx].mean(),row.acc)
            assert np.isclose(data['cost'][np.arange(len(y)),idx].mean(),row.input)
        for name,idx in [('MTL_head',f.positive_index.values.astype(int)),('always1',np.ones(len(y),int)),
                         ('L6',np.searchsorted(K,f.L6)),('MLP',np.searchsorted(K,f.MLP))]:
            records.append(dict(seed=seed,model=name,**ordinal(y[d],idx[d],idx[d],1),
                                D_acc=data['acc'][np.where(d)[0],idx[d]].mean()))
    pd.DataFrame(records).to_csv(out/'conditional.csv',index=False)
    for name in ['distribution','loss','tasks','threshold','cost','confusion']:
        Image.open(out/f'{name}.png').verify()
    print('Verified 5000 OOF rows, all policies and six plots.')


if __name__=='__main__':
    out = Path(sys.argv[1])
    if '--coverage' in sys.argv:
        coverage(out)
    else:
        check(out)
