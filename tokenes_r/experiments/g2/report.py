"""Paired, stratified question bootstrap of fixed out-of-fold predictions."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from ...baselines.budgets import comparisons, hull, route
from ...labels.budget import K


def corr(x, y):
    a, b = (rankdata(t, axis=-1) for t in (x, y))
    a -= a.mean(-1, keepdims=True)
    b -= b.mean(-1, keepdims=True)
    return (a*b).sum(-1)/np.sqrt((a*a).sum(-1)*(b*b).sum(-1))


def interval(x):
    return np.percentile(x, [2.5, 97.5])


def write(out, name, rows):
    with (out/(name+'.csv')).open('x') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(name, a, tables):
    ds, cost, acc = a['dataset'], a['tokens'], a['acc']
    rng = np.random.default_rng(42)
    groups = {d: np.flatnonzero(ds == d) for d in np.unique(ds)}
    boot = {d: rng.choice(ix, (1000, len(ix))) for d, ix in groups.items()}
    boot['all'] = np.column_stack(list(boot.values()))
    groups['all'] = np.arange(len(ds))
    for d, ix in groups.items():
        sample = boot[d]
        base = dict(metric=name, dataset=d, n=len(ix))
        for label in ('singleA', 'singleB', 'A', 'B', 'L5_hard'):
            counts = np.bincount(a[label][ix], minlength=8)
            tables['labels'].append(dict(**base, label=label, **dict(zip(map(str, K), counts))))
        near = (abs(a['A']-a['B']) <= 1).astype(float)
        one = (abs(a['singleA']-a['singleB']) <= 1).astype(float)
        gain = near-one
        low, high = interval(gain[sample].mean(1))
        tables['agreement'].append(dict(**base, L1_exact=(a['singleA'][ix]==a['singleB'][ix]).mean(),
            L6_exact=(a['A'][ix]==a['B'][ix]).mean(), L1_near=one[ix].mean(), L6_near=near[ix].mean(),
            gain=gain[ix].mean(), lo=low, hi=high))
        for method in ('A', 'L1', 'L6', 'retrieval'):
            x, y = a[method], a['B']
            low, high = interval(corr(x[sample], y[sample]))
            tables['spearman'].append(dict(**base, method=method, rho=corr(x[ix], y[ix]), lo=low, hi=high))
        c, q = cost[ix].mean(0), acc[ix].mean(0)
        frontier = hull(c, q)
        for j, k in enumerate(K):
            tables['fixed'].append(dict(**base, k=k, tokens=c[j], acc=q[j], hull=j in frontier))
    signs = np.random.default_rng(42).choice([-1., 1.], (1000, len(ds)))
    for j in range(1, 10):
        delta = j/10
        policies = comparisons(a, delta)
        main = (policies['L6']*acc).sum(1)
        target = (policies['L6']*cost).sum(1).mean()
        for method, p in policies.items():
            value = (p*acc).sum(1)
            tokens = (p*cost).sum(1)
            if not np.isclose(tokens.mean(), target, atol=1e-7, rtol=0):
                raise ValueError('cost mismatch')
            diff = main-value
            for d, ix in groups.items():
                low, high = interval(diff[boot[d]].mean(1))
                null = signs[:, ix] @ diff[ix]
                pvalue = (1 + (abs(null) >= abs(diff[ix].sum()) - 1e-10).sum()) / 1001
                tables['deployment'].append(dict(metric=name, dataset=d, delta=delta, method=method,
                    tokens=tokens[ix].mean(), acc=value[ix].mean(), L6_minus_method=diff[ix].mean(), permutation_p=pvalue,
                    lo=low, hi=high))
        for method in ('L1', 'L5', 'L6'):
            p = route(a[method+'_p'], delta)
            for d, ix in groups.items():
                tables['scan'].append(dict(metric=name, dataset=d, delta=delta, method=method,
                    tokens=(p[ix]*cost[ix]).sum(1).mean(), acc=(p[ix]*acc[ix]).sum(1).mean()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    tables = {k: [] for k in ('labels', 'agreement', 'spearman', 'fixed', 'deployment', 'scan')}
    for name in ('J1', 'String'):
        with np.load(args.run/(name+'.npz')) as data:
            evaluate(name, dict(data), tables)
    args.out.mkdir()
    for k, rows in tables.items():
        write(args.out, k, rows)


if __name__ == '__main__':
    main()
