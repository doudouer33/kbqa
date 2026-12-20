"""Fixed validation folds, nested prefixes and reusable independent CPU fits."""
import hashlib
import json
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, rel_entr
from ...routing.ordinal import objective
from ..g2.train import sha, key, rows, check
from .check import WORK, OLD, original

MAIN = (100, 200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800)
FOUR = (100, 200, 400, 640, 800, 1000, 1200, 1400, 1640)


def split(ds, fold, i, seed, four):
    rng = np.random.default_rng(seed)
    eligible = ds!='frames' if four else np.ones(len(ds), bool)
    val = np.flatnonzero(eligible & (fold==i))
    order = []
    for mask in ((fold>=0) & (fold!=i), fold==-1):
        groups = [rng.permutation(np.flatnonzero(mask & (ds==d))) for d in np.unique(ds[eligible & mask])]
        if groups:
            order.extend(np.stack(groups, axis=1).ravel())
    return np.array(order), val


def regularized(params, x, h, soft, scale):
    value, grad = objective(params, x, h, soft)
    if scale!=1:
        w = params[:-7]
        grad[:-7] += (scale-1)*w
        value += .5*(scale-1)*(w@w)
    return value, grad


def fit(x, h, soft, scale):
    result = minimize(regularized, np.r_[np.zeros(x.shape[1]), -2., np.ones(6)],
        args=(x, h, soft, scale), method='L-BFGS-B', jac=True,
        bounds=[(None, None)]*(x.shape[1]+1)+[(1e-6, None)]*6,
        options={'maxiter':2000, 'ftol':1e-11})
    check(result.success, result.message)
    return result.x


def data(full):
    a,x = original()
    check((WORK/'replay.sha256').read_text()==sha(OLD/'run1/String.npz'), 'replay required')
    if full:
        enc = np.load(WORK/'features.npz')
        new = np.load(WORK/'labels.npz')
        meta = json.loads((OLD/'run1/manifest.json').read_text())
        keys = list(map(key, rows(WORK/'questions.jsonl')))
        check(enc['questions']==sha(WORK/'questions.jsonl') and np.array_equal(keys,new['keys'])
              and len(set(keys) | set(map(tuple,a['keys'])))==2000 and
              json.loads(str(enc['files']))==meta['encoder'] and enc['torch']==meta['torch']
              and enc['transformers']==meta['transformers'] and enc['x'].shape==(1000,1024)
              and np.allclose(np.linalg.norm(enc['x'],axis=1),1), 'new alignment')
        x = np.vstack((x, enc['x']))
        for k in ['singleA','A','soft']:
            a[k] = np.concatenate((a[k], new[k]))
        a['dataset'] = np.concatenate((a['dataset'], new['keys'][:,0]))
        a['fold'] = np.r_[a['fold'], np.full(1000,-1)]
    return a,x


def experiments(full):
    a,x = data(full)
    root = WORK/'fits'
    root.mkdir(exist_ok=True)
    for variant, sizes in [('main',MAIN), ('four',FOUR), ('scaled',MAIN)]:
        for seed in range(42,47):
            for i in range(5):
                order,val = split(a['dataset'],a['fold'],i,seed,variant=='four')
                for n in sizes:
                    if n>len(order):
                        continue
                    train = np.sort(order[:n])
                    scale = n/800 if n!=800 and variant=='scaled' else 1
                    for m in ('L1','L6'):
                        h = a['A' if m=='L6' else 'singleA'][train]
                        soft = a['soft'][train] if m=='L6' else None
                        z = x[train]
                        digest = hashlib.sha256(f'{m}/{scale}/{sha_code()}'.encode())
                        for array in (train,z,h,soft):
                            if array is not None:
                                digest.update(array.tobytes())
                        path = root/(digest.hexdigest()+'.npy')
                        if not path.exists():
                            params = fit(z,h,soft,scale)
                            with path.with_suffix('.tmp').open('wb') as f:
                                np.save(f,params)
                            path.with_suffix('.tmp').replace(path)
                        params = np.load(path)
                        if n==800 and variant!='four':
                            check(np.allclose(x[val]@params[:-7],a[m][val]), '800 replay')
                        yield (variant,seed,i,n,m), train,val,params,a,x


def sha_code():
    return sha(__file_path)+sha(__file_path.parents[2]/'routing/ordinal.py')


from pathlib import Path
__file_path = Path(__file__)


if __name__=='__main__':
    for config,*_ in experiments('--full' in sys.argv):
        if config[2]==4 and config[-1]=='L6':
            print(config,flush=True)
