"""Contrasts for the protocol's P0 coverage, budget and order questions."""
import sys

import numpy as np

from .common import POS, roots, table
from .p0 import Analysis, formatted
from .stats import interval, ratio


def contrasts(work, out):
    a = Analysis(work)
    rows = []

    def compare(fields, group, strata, values):
        masks = [group & (strata == n) for n in (1, 0)]
        results = []
        for mask in masks:
            ix = np.flatnonzero(mask)
            w = a.w[:, ix]
            if len(ix):
                x = np.column_stack([np.ones(len(ix))] + [v[ix] for v in values.values()])
                estimates = w @ x
                results.append((ratio(estimates[:, 1:], estimates[:, :1]), estimates[0, 1:]))
            else:
                results.append((np.full((len(w), len(values)), np.nan), np.zeros(len(values))))
        for j, name in enumerate(values):
            rows.append(dict(**fields, metric=name, missing=int((group & (strata < 0)).sum()),
                             denominator_1=int(masks[0].sum()), numerator_1=results[0][1][j],
                             denominator_0=int(masks[1].sum()), numerator_0=results[1][1][j],
                             **interval(results[0][0][:, j]-results[1][0][:, j])))

    for g, mask in a.groups():
        error = mask & a.wrong
        for j, k in enumerate(POS, 1):
            values = {n: v for n, v in a.order[k].items() if n in ("original", "A_any", "A_mean", "A_flip")}
            if k == 64:
                values["Z"] = a.z
            for name, data in [("gold", a.matched), *a.hit.items()]:
                if name == "gold" and not (mask & (a.snapshot >= 0)).any():
                    continue
                strata = data[:, j]
                if name == "gold":
                    strata = np.where(a.snapshot >= 0, a.matched[:, j] == a.a["total"], -1)
                compare(dict(g, k=k, proxy=name, contrast="full_vs_incomplete" if name == "gold"
                             else "hit_vs_miss"), error, strata, values)
                new = np.where(data[:, j] < 0, -1, data[:, j] > data[:, j-1])
                compare(dict(g, k=k, proxy=name, contrast="gain_vs_none"), error, new,
                        dict(adjacent_flip=a.orig[:, j] != a.orig[:, j-1]))
    table(out/"coverage_delta.csv", formatted(rows))


if __name__ == "__main__":
    contrasts(*roots(sys.argv[1]))
