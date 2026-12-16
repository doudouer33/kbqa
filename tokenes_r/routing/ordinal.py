"""Proportional odds with increasing thresholds and analytic gradients."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax


def folds(dataset):
    rng = np.random.default_rng(42)
    out = np.empty(len(dataset), dtype=int)
    for d in np.unique(dataset):
        ix = rng.permutation(np.flatnonzero(dataset == d))
        out[ix] = np.arange(len(ix)) % 5
    return out


def retrieval(scores):
    p = softmax(scores, axis=1)
    return np.c_[scores[:, 0], -np.diff(scores), -(p*np.log(p)).sum(axis=1)]


def objective(params, x, hard, soft):
    w, gaps = params[:-7], params[-7:]
    logits = (x @ w)[:, None] - gaps.cumsum()
    p = expit(logits)
    y = hard[:, None] > np.arange(7)
    loss = np.where(y, 2*np.logaddexp(0, -logits), np.logaddexp(0, logits)).sum()
    grad = np.where(y, 2*(p-1), p)
    if soft is not None:
        # KL up to the constant target entropy.
        mass = -np.diff(np.pad(p, ((0, 0), (1, 1)), constant_values=(1, 0)))
        mass = np.maximum(mass, 1e-30)
        loss -= (soft*np.log(mass)).sum()
        grad -= np.diff(soft/mass, axis=1)*p*(1-p)
    dw = x.T @ grad.sum(axis=1) + w
    dg = -grad.sum(axis=0)[::-1].cumsum()[::-1]
    return loss + .5*(w @ w), np.r_[dw, dg]


def predict(x, fold, hard, soft=None, bm25=None):
    score, survival = np.empty(len(x)), np.empty((len(x), 7))
    for i in range(5):
        train = fold != i
        z = x
        if bm25 is not None:
            ref = bm25[train]
            z = np.c_[x, (bm25-ref.mean(0))/np.maximum(ref.std(0), 1e-8)]
        fit = minimize(objective, np.r_[np.zeros(z.shape[1]), -2., np.ones(6)],
                       args=(z[train], hard[train], None if soft is None else soft[train]),
                       method='L-BFGS-B', jac=True,
                       bounds=[(None, None)]*(z.shape[1]+1)+[(1e-6, None)]*6,
                       options={'maxiter': 2000, 'ftol': 1e-11})
        if not fit.success:
            raise RuntimeError(fit.message)
        score[~train] = z[~train] @ fit.x[:-7]
        survival[~train] = expit(score[~train, None] - fit.x[-7:].cumsum())
    return score, survival
