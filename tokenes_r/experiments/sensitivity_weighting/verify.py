"""Independent checks against the saved OOF probabilities and frozen lookup."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from ...baselines.budgets import FIXED, hull, match
from .run import ETA, K, MULTI


def verify(out):
    def load(name):
        return pd.read_csv(out/f'{name}.csv')
    data = dict(np.load(MULTI/'data.npz'))
    pred = pd.read_csv(out/'predictions.csv.gz',dtype={'qid':str})
    metrics = load('metrics').query("dataset=='all'").set_index(['model','eta'])
    folds = load('folds').query("split=='train'")
    assert len(folds)==125 and folds.success.all() and np.isfinite(folds.objective).all()
    w = load('weights')
    assert len(w)==150 and (w.min_weight>=0).all() and np.allclose(w.normalized,w.n)
    for prefix in ['before','share']:
        np.testing.assert_allclose(w[[f'{prefix}{k}' for k in K]].sum(axis=1),1)
    assert len(pred)==25000 and not pred.duplicated(['model','eta','dataset','split','qid']).any()
    assert set(metrics.index)=={('E0',1.)}|{(m,e) for m in ['E1','E2','E3'] for e in ETA}
    c,q = data['cost'].mean(0),data['acc'].mean(0)
    for key,r in pred.groupby(['model','eta']):
        m = metrics.loc[key]
        np.testing.assert_equal(r[['dataset','split','qid']].values,data['keys'][:1000])
        np.testing.assert_equal(r.fold.values,data['fold'][:1000])
        prob = r[[f'p{k}' for k in K]].values
        assert (prob>=0).all() and np.allclose(prob.sum(1),1)
        idx = (prob.cumsum(1)<.5).sum(1)
        np.testing.assert_equal(K[idx],r.k.values)
        np.testing.assert_equal(K[data['yb'][:,2].astype(int)],r.label.values)
        for col,field in [('acc','acc'),('input','cost'),('output','output'),('accept','ok')]:
            actual = data[field][np.arange(1000),idx]
            np.testing.assert_equal(actual,r[col].values)
            assert np.isclose(actual.mean(),m[col])
        mix = match(FIXED[hull(c,q)],data['cost'],m.input)
        assert np.isclose(mix@q,m.hull) and np.isclose(mix@c,m.input)
        assert m.net==round((m.acc-q[0])*1000)
    for _,g in load('types').groupby(['model','eta','definition']):
        m = metrics.loc[g.model.iloc[0],g.eta.iloc[0]]
        assert g.n.sum()==1000 and g.net.sum()==m.net and g.gain.sum()==m.gain
    assert len(load('paired'))==27 and np.isfinite(load('paired')[['delta','lo','hi']]).all().all()
    for name in ['eta','distribution','confusion','types','cost']:
        Image.open(out/f'{name}.png').verify()
    print('Verified 125 fits, 25000 OOF rows, cost matching, flips, intervals and five figures.')


if __name__=='__main__':
    verify(Path(sys.argv[1]))
