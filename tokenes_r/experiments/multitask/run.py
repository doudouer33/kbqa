"""Offline CPU experiment. Run as a module with a fresh output directory."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import train_test_split

from ..epsilon_sensitivity import run as ref
from ...labels.budget import K, robust, bootstrap, lower_bound

SEEDS = range(42, 47)


def types(obs):
    closed = obs[:, 0, 0].astype(bool)
    retrieval = obs[:, 1:]
    return np.where(closed, np.where(retrieval.all((1, 2)), 'B', 'C'),
                    np.where(retrieval.any((1, 2)), 'D', 'A'))


def targets(obs, soft, hard):
    kind = types(obs)
    d = kind == 'D'
    assert np.array_equal(hard > 0, d)
    pos = soft[:, 1:].copy()
    fallback = d & (pos.sum(1) == 0)
    pos[fallback] = np.eye(7)[hard[fallback]-1]
    pos[d] /= pos[d].sum(1, keepdims=True)
    assert np.allclose(pos[d].sum(1), 1)
    print(len(obs), np.unique(kind, return_counts=True), 'fallback', fallback.sum(), flush=True)
    return kind, torch.tensor(np.c_[obs[:, 0, 0], d, hard, soft, pos], dtype=torch.float)


class Router(nn.Module):
    def __init__(self, multi):
        super().__init__()
        self.multi = multi
        self.body = nn.Sequential(nn.Linear(1024, 128), nn.ReLU(), nn.Dropout(.3))
        self.score = nn.Linear(128, 1)
        self.gaps = nn.Parameter(torch.full((5 if multi else 6,), .54132485))
        self.binary = nn.Linear(128, 2) if multi else None

    def forward(self, x):
        h = self.body(x)
        score = self.score(h)
        cuts = F.pad(F.softplus(self.gaps).cumsum(0), (1, 0)) - 2
        logits = score - cuts
        prob = -torch.diff(torch.cat([torch.ones_like(score), logits.sigmoid(),
                                      torch.zeros_like(score)], 1), dim=1)
        return score, logits, prob, self.binary(h) if self.multi else None


def losses(model, x, y):
    _, logits, prob, binary = model(x)
    terms = {}
    if model.multi:
        miss, d = y[:, 0] == 0, y[:, 1] == 1
        terms['closed'] = F.binary_cross_entropy_with_logits(binary[:, 0], y[:, 0])
        if miss.any():
            terms['retrievable'] = F.binary_cross_entropy_with_logits(binary[miss, 1], y[miss, 1])
        if not d.any():
            return terms
        logits, prob, hard, soft = logits[d], prob[d], y[d, 2]-1, y[d, 11:]
    else:
        hard, soft = y[:, 2], y[:, 3:11]
    n = logits.size(1)
    above = hard[:, None] > torch.arange(n)
    ordinal = torch.where(above, 2*F.softplus(-logits), F.softplus(logits)).sum(1)
    kl = F.kl_div(prob.clamp_min(1e-30).log(), soft, reduction='none').sum(1)
    terms['budget'] = (ordinal+kl).mean()/n
    return terms


def fit(x, y, multi, seed, train, valid, history, meta, epochs=100):
    torch.manual_seed(seed)
    model = Router(multi)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    best, chosen = np.inf, 0
    for epoch in range(1, epochs+1):
        model.train()
        for idx in torch.as_tensor(train)[torch.randperm(len(train))].split(64):
            opt.zero_grad()
            sum(losses(model, x[idx], y[idx]).values()).backward()
            opt.step()
        model.eval()
        if valid is None:
            continue
        with torch.no_grad():
            for part, ix in [('train', train), ('inner', valid)]:
                values = {k: v.item() for k,v in losses(model, x[ix], y[ix]).items()}
                total = sum(values.values())
                history.append(dict(**meta, epoch=epoch, part=part, total=total, **values))
        if total < best:
            best, chosen = total, epoch
        if epoch-chosen >= 10:
            break
    return model, chosen


@torch.no_grad()
def predict(model, x):
    s, logits, p, binary = model(x)
    assert (p >= 0).all() and torch.allclose(p.sum(1), torch.ones(len(x)))
    idx = (logits > 0).sum(1)
    if model.multi:
        closed, retr = binary.sigmoid().T
        need = (1-closed)*retr
        return torch.column_stack((need*(p @ torch.arange(1., 8.)), (idx+1)*(need >= .5),
                                   closed, retr, need, idx+1, s, p)).numpy()
    return torch.column_stack((s, idx, p)).numpy()


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ref.DEST = out
    a, x = ref.data(True)
    blocks, b, output, status = ref.observed(a)
    obs = np.concatenate(blocks)
    assert np.array_equal(robust(obs), a['A']) and np.array_equal(robust(b), a['B'])
    assert np.array_equal(np.concatenate([bootstrap(t) for t in blocks]), a['soft'])
    kind, y = targets(obs, a['soft'], a['A'])
    kb, yb = targets(b, bootstrap(b), a['B'])
    lower = lower_bound(b)
    keys = np.vstack([a['keys'], np.load(ref.WORK/'labels.npz')['keys']])
    assert np.array_equal(keys[:, 0], a['dataset'])
    config = json.loads((out/'config.json').read_text())
    config.update(optimizer='AdamW', lr=.001, weight_decay=.0001, batch=64, patience=10,
                  torch=torch.__version__, epochs=100, inner=.15, hidden=128, dropout=.3,
                  train_epsilon=.1, eval_epsilon=.1, tau=.5, weights=[1,1,1])
    (out/'config.json').write_text(json.dumps(config, indent=2))
    np.savez(out/'data.npz', keys=keys, fold=a['fold'], kind=kind, kb=kb,
             original=types(a['acc'][:,:,None]), y=y.numpy(), yb=yb.numpy(),
             ok=lower >= lower.max(1, keepdims=True)-.1, acc=a['acc'], cost=a['tokens'],
             output=output, status=status.astype(str))
    cache = np.load(ref.WORK/'oof.npz')
    x = torch.tensor(x, dtype=torch.float)
    history, selected = [], []
    for fold in range(5):
        t, v = ref.split(a['dataset'], a['fold'], fold, 42, False)
        t = np.sort(t)
        assert len(t)==1800 and len(v)==200 and (v<1000).all() and (t>=1000).sum()==1000
        for seed in SEEDS:
            strata = np.char.add(keys[t,0], kind[t])
            # Pool only singleton strata with the same dataset, closed-correct group.
            for label in np.unique(strata):
                mask = strata == label
                if mask.sum() == 1:
                    assert label == "framesB"
                    strata[mask] = "framesC"
            tr, val = train_test_split(t, test_size=.15, random_state=seed,
                                       stratify=strata)
            arrays = dict(train=t, valid=v, inner=val)
            for name in ['MLP','MTL']:
                meta = dict(seed=seed, fold=fold, model=name)
                args = x, y, name=='MTL', seed
                _, n = fit(*args, tr, val, history, meta)
                assert n > 0
                selected.append(dict(**meta, epochs=n))
                model, _ = fit(*args, t, None, history, meta, n)
                arrays[name] = predict(model, x[v])
                arrays[name+'_train'] = predict(model, x[t])
            for name in ['L1','L6']:
                score = cache[f'main_{seed}_1800_{name}']
                assert np.array_equal(score,cache[f'main_42_1800_{name}'])
            np.savez(out/f'{seed}_{fold}.npz', **arrays)
            pd.DataFrame(history).to_csv(out/'loss.csv',index=False)
            pd.DataFrame(selected).to_csv(out/'epochs.csv',index=False)
            print(fold, seed, selected[-2:], flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
