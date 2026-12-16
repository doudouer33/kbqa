"""Cost matching uses only token counts and train-fold quality."""
import numpy as np

FIXED = np.eye(8)


def match(policies, cost, target):
    """Interpolate a sequence of policies with increasing realized cost."""
    previous = policies[0]
    left = (cost * previous).sum(axis=1).mean()
    for policy in policies[1:]:
        right = (cost * policy).sum(axis=1).mean()
        if right >= target - 1e-8:
            t = np.clip((target-left)/(right-left), 0, 1) if right > left else 0
            return (1-t)*previous + t*policy
        left, previous = right, policy
    raise ValueError('unreachable token target')


def hull(cost, acc):
    points = []
    for i in range(8):
        while len(points) >= 2:
            a, b = points[-2:]
            if (acc[b]-acc[a])*(cost[i]-cost[b]) > (acc[i]-acc[b])*(cost[b]-cost[a]):
                break
            points.pop()
        points.append(i)
    return points


def dataset_policies(ds, cost, acc, train):
    # Merge the concave frontiers in decreasing marginal accuracy/token order.
    edges = []
    for d in np.unique(ds):
        ix = train & (ds == d)
        c, a = cost[ix].mean(0), acc[ix].mean(0)
        path = hull(c, a)
        edges.extend(((a[j]-a[i])/(c[j]-c[i]), d, j) for i, j in zip(path, path[1:]))
    policy = FIXED[np.zeros((~train).sum(), dtype=int)]
    result = [policy.copy()]
    for _, d, j in sorted(edges, reverse=True):
        policy[ds[~train] == d] = FIXED[j]
        result.append(policy.copy())
    return result


def shuffled(policy, ds, cost):
    out = np.empty_like(policy)
    for d in np.unique(ds):
        ix = ds == d
        expected = policy[ix].mean(0)
        target = (cost[ix]*policy[ix]).sum(1).mean()
        out[ix] = match([FIXED[0], expected, FIXED[-1]], cost[ix], target)
    return out


def route(p, delta):
    return FIXED[(p > delta).sum(1)]


def comparisons(a, delta):
    cost, ds, fold = a['tokens'], a['dataset'], a['fold']
    main = route(a['L6_p'], delta)
    result = {'L6': main, 'random': shuffled(main, ds, cost)}
    for i in range(5):
        ix = fold == i
        target = (cost[ix]*main[ix]).sum(1).mean()
        paths = {'dataset': dataset_policies(ds, cost, a['acc'], ~ix)}
        for name in ('L5', 'L1'):
            paths[name] = [FIXED[0]] + [route(a[name+'_p'][ix], j/10)
                                         for j in range(9, 0, -1)] + [FIXED[7]]
        for name, path in paths.items():
            result.setdefault(name, np.empty_like(main))[ix] = match(path, cost[ix], target)
    return result
