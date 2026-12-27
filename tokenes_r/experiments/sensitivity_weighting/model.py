"""L6 with mean-one sample weights. Indices, not passage counts, are targets."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def sensitivity(obs):
    means = obs.mean(-1)
    s = np.ptp(means, axis=1)
    return np.where(means[:, 0] == 1, np.where(s == 0, 'B', 'C'),
                    np.where(s == 0, 'A', 'D')), s


def weights(model, eta, kind, s):
    if model == 'E0':
        return np.ones(len(s))
    if model == 'E1':
        return np.where(kind == 'A', eta, 1.)
    if model == 'E2':
        return np.where(np.isin(kind, ['A', 'B']), eta, 1.)
    if model == 'E3':
        return eta + (1-eta)*s
    raise ValueError(model)


def normalize(raw):
    assert np.all(raw >= 0) and raw.sum() > 0
    w = raw / raw.mean()
    assert np.isclose(w.mean(), 1)
    return w


def objective(params, x, hard, soft, weight):
    # Preserve ordinal.objective's reduction order and omit constant target entropy.
    w, gaps = params[:-7], params[-7:]
    logits = (x @ w)[:, None] - gaps.cumsum()
    p = expit(logits)
    y = hard[:, None] > np.arange(7)
    scale = weight[:, None]
    loss = (scale*np.where(y, 2*np.logaddexp(0, -logits), np.logaddexp(0, logits))).sum()
    grad = np.where(y, 2*(p-1), p)
    if soft is not None:
        mass = -np.diff(np.pad(p, ((0, 0), (1, 1)), constant_values=(1, 0)))
        mass = np.maximum(mass, 1e-30)
        loss -= (scale*(soft*np.log(mass))).sum()
        grad -= np.diff(soft/mass, axis=1)*p*(1-p)
    grad *= scale
    dw = x.T @ grad.sum(axis=1) + w
    dg = -grad.sum(axis=0)[::-1].cumsum()[::-1]
    return loss + .5*(w @ w), np.r_[dw, dg]


def fit(x, hard, soft, weight):
    result = minimize(objective, np.r_[np.zeros(x.shape[1]), -2., np.ones(6)],
                      args=(x, hard, soft, weight), method='L-BFGS-B', jac=True,
                      bounds=[(None, None)]*(x.shape[1]+1)+[(1e-6, None)]*6,
                      options={'maxiter': 2000, 'ftol': 1e-11})
    if not result.success:
        raise RuntimeError(result.message)
    return result
