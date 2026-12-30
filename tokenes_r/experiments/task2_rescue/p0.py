"""Stratified descriptive analysis of frozen outcomes. No import from the fitting path."""
from collections import defaultdict
import csv
import sys

import numpy as np

from .common import (BATCHES, DATASETS, GOLD, K, POS, SIZES, check_files, implementation,
                     inventory, require, roots, seal, sealed, sha, stamp, table)
from .stats import interval, ratio, weights


def level(covered, total):
    """0 zero, 1 partial, 2 full, -1 absent."""
    return np.where((total <= 0) | (covered < 0), -1,
                    np.where(covered == 0, 0, np.where(covered == total, 2, 1)))


def bin_and_gap(hit, ranks):
    """Ranks are one based. Repeated hits from one article cannot form a gap."""
    shown = hit[np.asarray(ranks)-1]
    pos = np.flatnonzero(shown > 0)
    if not len(pos):
        return -1, -1
    location = int(3*(int(pos[0])+.5)/len(ranks))
    # A closest pair of different IDs is adjacent in the sequence of matched positions.
    gaps = np.diff(pos)[np.diff(shown[pos]) != 0]
    return location, int(gaps.min()) if len(gaps) else -1


def positions(y, ranks, hit, ids):
    """Only original-pool non-original orders 1..7. Average inside each question first."""
    shape = (len(y), 7)
    loc, gap = (np.full(shape, -1) for _ in range(2))
    for i in ids:
        for m in range(7):
            loc[i, m], gap[i, m] = bin_and_gap(hit[i], ranks[i, m])
    return loc, gap


def paired_bins(y, first, second):
    def avg(mask):
        return ratio(np.where(mask, y, 0).sum(1), mask.sum(1))
    a, b = avg(first), avg(second)
    both = np.isfinite(a) & np.isfinite(b)
    selected = first | second
    varying = ((selected & (y == 0)).any(1) & (selected & (y == 1)).any(1))
    return a, b, both, varying


LEVELS = ("zero", "partial", "full")
ORDER_METRICS = ("original", "A_any", "A_mean", "A_flip")


class Analysis:
    def __init__(self, work):
        info = sealed(work/"audit/complete.json")
        check_files(work/"audit", info["artifacts"])
        with np.load(work/"audit/slots.npz") as obj:
            self.a = dict(obj)
        self.ds = self.a["keys"][:, 0]
        self.batch = self.a["batch"]
        self.w = weights(self.ds, self.batch).astype(float)
        self.y = self.a["y"]
        self.orig = self.y[:, :, 0]
        self.wrong = self.orig[:, 0] == 0
        self.z = self.orig[:, 1:].max(1)
        self.za = self.y[:, 1:, :4].max(axis=(1, 2))
        self.zb = np.maximum(self.y[:, 1:3].max(axis=(1, 2)), self.y[:, 3:, 4:].max(axis=(1, 2)))
        self.snapshot = level(self.a["available"], self.a["total"])
        self.matched = self.a["matched"]
        self.output = defaultdict(list)
        self.order = {}
        for j, k in enumerate(K):
            group = self.y[:, j, :SIZES[1][j]]
            measures = dict(original=group[:, 0], A_any=group.max(1), A_mean=group.mean(1))
            if k >= 2:
                measures.update(A_flip=np.ptp(group, axis=1), other_A_mean=group[:, 1:].mean(1),
                                original_minus_other_A=group[:, 0]-group[:, 1:].mean(1))
            if k >= 4:
                b, all8 = self.y[:, j, 4:], self.y[:, j]
                measures.update(B_mean=b.mean(1), B_flip=np.ptp(b, axis=1), eight_mean=all8.mean(1),
                                eight_flip=np.ptp(all8, axis=1), eight_any=all8.max(1),
                                original_minus_B=group[:, 0]-b.mean(1), A_minus_B=group.mean(1)-b.mean(1),
                                original_minus_other7=group[:, 0]-all8[:, 1:].mean(1))
            self.order[k] = measures
        self.hit = {}
        for typ in ("whole", "substring"):
            mask = self.a[typ]
            self.hit[typ] = np.stack([np.where(mask[:, 0] < 0, -1, (mask[:, :k] > 0).any(1).astype(int))
                                      for k in K], axis=1)

    def groups(self, combined=False, original=False):
        for b, name in enumerate(BATCHES):
            if original and b:
                continue
            group = self.batch == b
            for d in (*DATASETS, "all"):
                part = group if d == "all" else group & (self.ds == d)
                if part.any():
                    yield dict(batch=name, dataset=d), part
        if combined:
            for d in (*DATASETS[:4], "all"):
                yield dict(batch="combined", dataset=d), (self.ds == d if d != "all" else self.batch >= 0)

    def add(self, target, fields, mask, values, *, missing=0):
        """One denominator per set of metrics. Weight sums carry all orders and budgets jointly."""
        ix = np.flatnonzero(mask)
        names = list(values)
        if ix.size:
            data = np.stack([np.asarray(values[m])[ix] for m in names], axis=1).astype(float)
            require(np.isfinite(data).all(), "ineligible value in denominator")
            count = self.w[:, ix] @ np.column_stack((np.ones(len(ix)), data))
            estimates = ratio(count[:, 1:], count[:, :1])
        else:
            count = np.zeros((len(self.w), len(names)+1))
            estimates = np.full((len(self.w), len(names)), np.nan)
        for i, name in enumerate(names):
            self.output[target].append(dict(**fields, metric=name, denominator=len(ix),
                                            numerator=float(count[0, i+1]), missing=int(missing),
                                            **interval(estimates[:, i])))

    def labels(self):
        for g, mask in self.groups(combined=True):
            error = mask & self.wrong
            self.add("labels", g, mask, dict(closed_wrong=self.wrong))
            self.add("labels", g, error, dict(Z=self.z, not_Z=1-self.z, Z_A=self.za,
                                             reorder_only=self.za-self.z, A_never=1-self.za))
            self.add("labels", g, error & (self.za == 1), dict(reorder_share=1-self.z))
            groups = [("A", self.za)]
            if g["batch"] == "original":
                self.add("labels", g, error, dict(Z_B=self.zb))
                groups.append(("B", self.zb))
            for name, target in groups:
                self.add("transition", dict(g, group=name), error,
                         {f"{a}{z}": (target == a) & (self.z == z) for a in (0, 1) for z in (0, 1)})
            self.add("labels", g, error, {f"first_k{k}": (self.orig[:, :j].sum(1) == 0) &
                                         (self.orig[:, j] == 1) for j, k in enumerate(POS, 1)})
            self.add("labels", g, error, {f"success_count_{n}": self.orig[:, 1:].sum(1) == n
                                         for n in range(8)})

    def order_changes(self):
        for g, mask in self.groups():
            for scope, group in [("all", mask), ("wrong", mask & self.wrong)]:
                for k in POS:
                    values = self.order[k]
                    selected = dict(values) if g["batch"] == "original" else {
                        n: v for n, v in values.items() if n in (*ORDER_METRICS, "other_A_mean",
                                                                 "original_minus_other_A")}
                    fields = dict(g, scope=scope, k=k, orders_A=min(4, SIZES[1][K.index(k)]),
                                  orders_B=4 if k >= 4 and g["batch"] == "original" else 0)
                    self.add("orders", fields, group, selected)
                    if k == 1:
                        self.add("orders", fields, group & False,
                                 dict(A_flip=self.z, original_minus_other_A=self.z), missing=group.sum())

    def coverage(self):
        for g, mask in self.groups():
            gold = self.snapshot >= 0
            if g["batch"] == "original" and g["dataset"] in (*GOLD, "all"):
                available = mask & gold
                self.add("snapshot", g, available,
                         dict(full=self.snapshot == 2, partial=self.snapshot == 1, zero=self.snapshot == 0,
                              any_absent=self.a["absent"] > 0, any_unaligned=self.a["unaligned"] > 0),
                         missing=(mask & ~gold).sum())
                self.add("snapshot", g, available,
                         dict(articles_per_question=self.a["total"], available_per_question=self.a["available"],
                              absent_per_question=self.a["absent"], unaligned_per_question=self.a["unaligned"]),
                         missing=(mask & ~gold).sum())
            for scope, group in [("all", mask), ("wrong", mask & self.wrong)]:
                for j, k in enumerate(POS, 1):
                    levels = level(self.matched[:, j], self.a["total"])
                    for proxy in ("gold", "whole", "substring"):
                        strata = levels if proxy == "gold" else self.hit[proxy][:, j]
                        base = dict(g, scope=scope, k=k, proxy=proxy)
                        missing = int((group & (strata < 0)).sum())
                        names = LEVELS if proxy == "gold" else ("miss", "hit")
                        subsets = [("any", group)]
                        if proxy == "gold" and (group & gold).any():
                            subsets.extend((name, group & (self.snapshot == s)) for s, name in enumerate(LEVELS))
                        for snap, subset in subsets:
                            valid = subset & (strata >= 0)
                            na = missing if snap == "any" else 0
                            self.add("coverage_rates", dict(base, snapshot=snap), valid,
                                     {name: strata == i for i, name in enumerate(names)}, missing=na)
                            for i, name in enumerate(names):
                                m = valid & (strata == i)
                                fields = dict(base, snapshot=snap, level=name)
                                measures = {n: self.order[k][n] for n in ORDER_METRICS if n in self.order[k]}
                                if k == 64 and scope == "wrong":
                                    measures["Z"] = self.z
                                self.add("coverage", fields, m, measures, missing=na)
                                if k == 1:
                                    self.add("coverage", fields, m & False, dict(A_flip=self.z),
                                             missing=na+m.sum())

    def budget(self):
        for g, mask in self.groups():
            for j, k in enumerate(POS, 1):
                prev, now = self.orig[:, j-1], self.orig[:, j]
                self.add("budget_changes", dict(g, k_from=0, k=k, scope="closed_wrong",
                                               proxy="none", gain="any"), mask & self.wrong, dict(rescue=now))
                self.add("budget_changes", dict(g, k_from=0, k=k, scope="closed_right",
                                               proxy="none", gain="any"), mask & ~self.wrong, dict(harm=1-now))
                for proxy, data in [("gold", self.matched), *self.hit.items()]:
                    fields = dict(g, k_from=K[j-1], k=k, scope="adjacent_wrong", proxy=proxy)
                    error = mask & self.wrong
                    observed = error & (data[:, j] >= 0)
                    delta = data[:, j]-data[:, j-1]
                    require((delta[observed] >= 0).all(), "prefix evidence decreased")
                    for name, condition in (("zero", delta == 0), ("positive", delta > 0)):
                        self.add("budget_changes", dict(fields, gain=name), observed & condition,
                                 {f"{a}{b}": (prev == a) & (now == b) for a in (0, 1) for b in (0, 1)}
                                 | {"flip": prev != now}, missing=(error & ~observed).sum())

    def location(self):
        for j, k in enumerate(K[3:], 3):
            y = self.y[:, j, 1:]
            ranks = self.a["ranks"][:, j, 1:, :k]
            for proxy in ("whole", "gold"):
                hit = self.a[proxy]
                eligible = (self.batch == 0) & (hit[:, 0] >= 0)
                loc, gap = positions(y, ranks, hit, np.flatnonzero(eligible))
                bins = [("first", "middle", loc == 0, loc == 1),
                        ("last", "middle", loc == 2, loc == 1)]
                if proxy == "gold":
                    bins.append(("adjacent", "separated", gap == 1, gap > 1))
                for left, right, first, second in bins:
                    a, b, both, varying = paired_bins(y, first, second)
                    for g, mask in self.groups(original=True):
                        for scope, group in [("all", mask), ("wrong", mask & self.wrong)]:
                            m = group & eligible
                            hit_any = (loc >= 0).any(1)
                            usable = (gap >= 1).any(1) if left == "adjacent" else hit_any
                            compare = m & both
                            fields = dict(g, k=k, scope=scope, proxy=proxy, left=left, right=right,
                                          population=int(group.sum()), with_hit=int((m & hit_any).sum()),
                                          eligible=int((m & usable).sum()), comparable=int(compare.sum()),
                                          flips=int((compare & varying).sum()),
                                          flips_any7=int((compare & (np.ptp(y, axis=1) > 0)).sum()))
                            missing = (group & ~eligible).sum()
                            self.add("positions", fields, compare,
                                     dict(left_mean=a, right_mean=b, difference=a-b, flip=varying),
                                     missing=missing)
                            self.add("positions", fields, m & usable, dict(comparable_share=both), missing=missing)

    def run(self):
        self.labels()
        self.coverage()
        self.budget()
        self.order_changes()
        self.location()
        return self.output


def formatted(rows):
    for row in rows:
        yield {k: ("NA" if isinstance(v, float) and not np.isfinite(v) else v) for k, v in row.items()}


def summarize_tables(work, out):
    data = Analysis(work).run()
    with (work/"audit/audit.csv").open() as f:
        data["audit"] = list(csv.DictReader(f))
    for name, records in data.items():
        table(out/(name+".csv"), formatted(records))
    return list(data)


def run(work, out):
    start = stamp()
    code = implementation("p0.py", "stats.py", "config.py")
    lock = work/"p0.json"
    if lock.exists():
        info = sealed(lock)
        require(code == info["implementation"] and info["audit"] == sha(work/"audit/complete.json"),
                "P0 version")
        check_files(out, info["artifacts"])
        return
    names = summarize_tables(work, out)
    seal(lock, dict(start=start, end=stamp(), implementation=code, audit=sha(work/"audit/complete.json"),
                    artifacts=inventory(out, [out/(name+".csv") for name in names])))
    print("P0 tables", names)


if __name__ == "__main__":
    run(*roots(sys.argv[1]))
