"""Order-dependent, label-free covariates from frozen retrieval features."""
import numpy as np

from ..task2_rescue.common import POS, require
from ..task2_rescue.features import terms
from .common import CFG, SLOTS, N


def derangement(k, rng):
    base = np.arange(k)
    if k == 1:
        return base
    while True:
        draw = rng.permutation(k)
        if (draw != base).all():
            return draw


def covariates(orders, cosine, lengths, best, other, gain):
    """orders[m,j] is the zero-based original rank displayed at j."""
    k = len(cosine)
    require(orders.ndim == 2 and orders.shape[1] == k and
            np.all(np.sort(orders, axis=1) == np.arange(k)), "not a permutation")
    u = (np.arange(k)+.5)/k
    edge = abs(2*u-1)
    a = cosine[orders]
    v = u[orders]
    length = lengths[orders].astype(float)
    middle = (length.cumsum(1)-.5*length)/length.sum(1)[:, None]
    pos = np.argsort(orders, axis=1)
    top = u[pos[:, best]]
    left = middle[np.arange(len(pos)), pos[:, best]]
    sim_weight = np.exp(10*(a-cosine[best]))
    sim_weight /= sim_weight.sum(axis=1, keepdims=True)
    center = sim_weight @ u
    spread = np.sqrt((sim_weight*(u-center[:, None])**2).sum(axis=1))
    top_two = np.argsort(-cosine, kind="stable")[:2]
    gap = abs(top-u[pos[:, top_two[-1]]])
    zeros = np.zeros(len(pos))
    if other is not None:
        partner = u[pos[:, other]]
        extra = (zeros+gain, abs(partner-top), (partner+top)/2,
                 (abs(2*partner-1)+abs(2*top-1))/2)
    else:
        extra = (zeros,)*4
    centered = a-cosine.mean()
    return np.column_stack((u[pos[:, 0]], top, zeros+u[best], zeros+cosine[best],
                            left, 1-left, a[:, 0], a[:, -1], ((v-.5) @ (u-.5))/k,
                            centered @ (u-.5)/k, centered @ (edge-edge.mean())/k,
                            center, spread, gap, *extra))


def position_arrays(items, cosines, lengths, ranks):
    """A and B features are stored separately. A control changes only display slots."""
    n = len(items)
    rng = np.random.default_rng(CFG["position_control_seed"])
    x = np.zeros((n, 2, 7, 4, len(CFG["positions"])), np.float32)
    xb = np.zeros((min(N, n), 2, 5, 4, x.shape[-1]), np.float32)
    maps = np.full((n, 7, 64), -1, np.int8)
    for i, (question, docs) in enumerate(items.values()):
        words = set(terms(question))
        hits = [words.intersection(terms(p.text())) for p in docs]
        for j, k in enumerate(POS):
            a = cosines[i, :k]
            best = int(a.argmax())
            gains = [len(hits[h]-hits[best]) if docs[h].article != docs[best].article
                     else 0 for h in range(k)]
            other = max(range(k), key=lambda h: (gains[h], a[h], -h))
            gain = gains[other]/max(len(words), 1)
            if not gain:
                other = None
            maps[i, j, :k] = perm = derangement(k, rng)
            count = SLOTS[j]
            b_available = k >= 4 and i < N
            order = ranks[i, j+1, :count+(4 if b_available else 0), :k].astype(int)-1
            # Vectorize across slots, but no quantity is fitted across orders.
            together = np.concatenate([order, order[:, perm]])
            features = covariates(together, a, lengths[i, :k], best, other, gain)
            features = features.reshape(2, len(order), -1)
            x[i, :, j, :count] = features[:, :count]
            if b_available:
                xb[i, :, j-2] = features[:, count:]
        if (i+1) % 500 == 0:
            print("position covariates", i+1, flush=True)
    require(np.isfinite(x).all() and np.isfinite(xb).all(), "non-finite positions")
    return x, xb, maps
