"""Rebuild String supervision from the frozen Reader mapping, then replay G2."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from ..g2.train import sha, rows, key, check
from ...labels.budget import K, group, single, robust, bootstrap
from ...routing.ordinal import folds, predict

CACHE = Path('tokenes_r/cache')
OLD = CACHE/'g2-1216'
WORK = CACHE/'learning_curve-2000'
OUT = Path('tokenes_r/results/learning_curve')
QUESTIONS = CACHE/'formal-v6-g0-g2-001/questions.jsonl'


def original():
    pool = list(map(key, rows(QUESTIONS)))
    meta = json.loads((OLD/'run1/manifest.json').read_text())
    enc = np.load(OLD/'features.npz')
    check(sha(OLD/'features.npz') == meta['features'] and
          enc['questions'] == sha(QUESTIONS) == meta['inputs'][str(QUESTIONS)], 'features')
    a = dict(np.load(OLD/'run1/String.npz'))
    check(np.array_equal(pool, a['keys']) and np.array_equal(a['dataset'], a['keys'][:, 0])
          and np.array_equal(folds(a['dataset']), a['fold']), 'alignment')
    return a, enc['x'].astype(float)


def replay():
    a, x = original()
    pool, ds, xx, _, data, meta = load_frozen()
    check(meta == json.loads((OLD/'run1/manifest.json').read_text()), 'manifest')
    y = data[1]
    for name, values in dict(singleA=single(y), A=robust(group(y)), soft=bootstrap(group(y)),
                             B=robust(group(y, True)), acc=y[:, :, 0]).items():
        check(np.array_equal(a[name], values), name)
    for m, target in [('L1', .0171), ('L6', -.0063)]:
        score, p = predict(x, a['fold'], a['singleA'] if m=='L1' else a['A'],
                           None if m=='L1' else a['soft'])
        rho = spearmanr(score, a['B']).statistic
        print(m, rho, abs(score-a[m]).max())
        check(round(rho, 4)==target and np.allclose(score, a[m]) and
              np.allclose(p, a[m+'_p']), 'G2 mismatch')
    (WORK/'replay.sha256').write_text(sha(OLD/'run1/String.npz'))


def load_frozen():
    from ..g2.train import load
    return load(CACHE, OLD/'features.npz')


if __name__ == '__main__':
    replay()
