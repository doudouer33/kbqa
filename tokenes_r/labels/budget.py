"""All labels are grid indices, never passage counts."""
import numpy as np
from scipy.special import softmax

K = np.array([0, 1, 2, 4, 8, 16, 32, 64])


def sufficient(lower, epsilon=.1):
    return (lower >= lower.max(axis=-1, keepdims=True) - epsilon).argmax(axis=-1)


def group(y, b=False):
    # Repeat exact low-k populations only for rectangular storage.
    low = y[:, :3, [0, 1, 0, 1]].copy()
    low[:, :2] = y[:, :2, :1]
    return np.concatenate((low, y[:, 3:, 4:8] if b else y[:, 3:, :4]), axis=1)


def lower_bound(obs):
    se = obs.std(axis=-1, ddof=1) / 2
    se[..., :3] = 0
    return obs.mean(axis=-1) - .5 * se


def robust(obs, epsilon=.1):
    return sufficient(lower_bound(obs), epsilon)


def bootstrap(obs, epsilon=.1):
    rng = np.random.default_rng(42)
    result = []
    for batch in np.array_split(obs, 20):
        samples = np.repeat(batch[:, None], 200, axis=1)
        high = samples[:, :, 3:]
        high[:] = np.take_along_axis(high, rng.integers(4, size=high.shape), axis=-1)
        result.append(np.eye(8)[robust(samples, epsilon)].mean(axis=1))
    return np.concatenate(result)


def dars(obs, tokens):
    sd = obs.std(axis=-1, ddof=1)
    sd[:, 2] = obs[:, 2, :2].std(axis=-1, ddof=1)
    cost = group(tokens).mean(axis=-1)
    utility = obs.mean(axis=-1) - .5 * sd - .1 * cost / cost[:, -1:]
    return utility.argmax(axis=1), softmax(utility, axis=1)


def single(y, b=False):
    orders = [0, 0, 1, 4, 4, 4, 4, 4] if b else [0]*8
    return y[:, np.arange(8), orders].argmax(axis=1)
