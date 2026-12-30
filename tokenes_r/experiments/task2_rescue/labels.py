"""Strict valid-slot and label definitions. -1 is always ineligible or absent."""
import numpy as np

from .common import K, POS, SIZES, require


def validate_order(hits, row):
    k, o = row["k"], row["order_id"]
    ranks = row["original_ranks"]
    require(k in K and sorted(ranks) == list(range(1, k+1)), "illegal prefix permutation")
    require(o or ranks == list(range(1, k+1)), "not the original order")
    require(row["paragraph_ids"] == [hits[i-1]["id"] for i in ranks], "wrong paragraph IDs")


def summarize(y, batch):
    require(y.shape == (8, 8) and batch in (0, 1), "shape")
    valid = np.arange(8) < np.asarray(SIZES[batch])[:, None]
    require(np.isin(y[valid], (0, 1)).all() and (y[~valid] == -1).all(), "invalid slots")
    closed = int(y[0, 0])
    original = y[1:, 0]
    z = int(original.max()) if not closed else None
    a = int(y[1:, :4].max()) if not closed else None
    b = int(max(y[1:3].max(), y[3:, 4:].max())) if not (batch or closed) else None
    return dict(closed=closed, mask="".join(str(int(x)) for x in original),
                first=next((k for k, hit in zip(POS, original) if hit), None),
                successes=int(original.sum()), z=z, z_a=a, z_b=b, valid=int(valid.sum()))
