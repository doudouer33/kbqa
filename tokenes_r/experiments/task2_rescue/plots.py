"""Publication figures drawn exclusively from the audited aggregates or local OOF scores."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .common import BATCHES, DATASETS, POS, atomic, require, roots

NAVY = "#173052"
BLUE = "#2565a8"
TEAL = "#007b70"
ORANGE = "#c15c17"
PURPLE = "#8553a4"
GREY = "#58687a"
LIGHT = "#dbe4ec"
NAMES = dict(zip(DATASETS, ("NQ", "TriviaQA", "HotpotQA", "MuSiQue", "FRAMES")))
BATCH_NAMES = dict(original="Original", added="Added")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": NAVY,
                     "axes.edgecolor": LIGHT, "axes.titlecolor": NAVY, "text.color": NAVY,
                     "ytick.color": GREY, "xtick.color": GREY, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 11,
                     "axes.titlepad": 10, "axes.axisbelow": True, "grid.color": LIGHT, "grid.alpha": .75,
                     "axes.grid": True, "legend.frameon": False, "legend.fontsize": 9,
                     "lines.linewidth": 1.9, "pdf.fonttype": 42, "pdf.compression": 9,
                     "savefig.bbox": "tight", "savefig.pad_inches": .13})


def export(fig, root, name):
    for fmt, metadata in (("png", {"Software": "Matplotlib"}), ("pdf", {"CreationDate": None})):
        with atomic(root/f"{name}.{fmt}") as stream:
            fig.savefig(stream, dpi=200, format=fmt, metadata=metadata)
    plt.close(fig)


def band(ax, x, data, color, label, marker="o", ls="-", shade=True):
    x, v = np.asarray(x), np.asarray(data.value)
    ax.plot(x, v, color=color, marker=marker, label=label, ms=4.5, ls=ls)
    if shade:
        ax.fill_between(x, data.low.to_numpy(), data.high.to_numpy(), color=color, alpha=.10, linewidth=0)


def budget_axis(ax, budgets):
    ax.set_xticks(range(len(budgets)), budgets)
    ax.set_xlabel("BM25 prefix length $k$")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(False, axis="x")


def p0_figures(out, dest):
    labels = pd.read_csv(out/"labels.csv")
    fig, axes = plt.subplots(1, 2, sharex=True, figsize=(10.6, 4.1), layout="constrained")
    for b, ax in zip(BATCHES, axes):
        datasets = list(DATASETS if b == "original" else DATASETS[:4])
        data = labels[labels.batch == b].pivot(index="dataset", columns="metric", values="numerator").loc[datasets]
        x = np.arange(len(data))
        ax.grid(False, axis="y")
        ax.barh(x, data.Z, color=BLUE, height=.53)
        ax.barh(x, data.reorder_only, color="#f4aa68", left=data.Z, height=.53)
        if b == "original":
            ax.scatter(data.Z_B, x, color=NAVY, s=28, marker="D", edgecolor="white", lw=.7, zorder=5)
        for i, line in enumerate(data.itertuples()):
            ax.text(line.Z/2, i, f"{line.Z:.0f}", color="white", va="center", ha="center", weight="bold")
            ax.text(max(line.Z_A, getattr(line, "Z_B", 0))+2.5, i, f"+{line.reorder_only:.0f}",
                    color=ORANGE, va="center", weight="bold")
        ax.set_yticks(x, [f"{NAMES[d]}  ({int(n)})" for d, n in zip(datasets, data.closed_wrong)])
        ax.set_title(f"{BATCH_NAMES[b]}  ·  {int(data.closed_wrong.sum())} closed-book errors", loc="left")
        ax.set_ylim(4.6, -.55)
        ax.set_xlim(0, 115)
        ax.set_xlabel("Questions rescued")
    fig.legend(handles=[Patch(color=BLUE, label="Original order (Z)"),
                        Patch(color="#f4aa68", label="A rescues with Z = 0"),
                        Line2D([], [], color=NAVY, marker="D", ls="", label="B rescues (original pool only)")],
               loc="outside lower center", ncol=3)
    export(fig, dest, "p0_labels")

    data = pd.read_csv(out/"coverage.csv")
    data = data[(data.dataset == "all") & (data.scope == "wrong") &
                (data.snapshot == "any") & (data.metric == "original")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, (b, proxy, title) in zip(axes, [("original", "gold", "Original · gold articles"),
                                           ("original", "whole", "Original · answer match"),
                                           ("added", "whole", "Added · answer match")]):
        if proxy == "gold":
            groups = [("gold", "full", TEAL, "Full"), ("gold", "partial", BLUE, "Partial"),
                      ("gold", "zero", GREY, "None")]
        else:
            groups = [("whole", "hit", TEAL, "Whole hit"), ("whole", "miss", BLUE, "Whole miss"),
                      ("substring", "hit", ORANGE, "Substring hit"), ("substring", "miss", PURPLE, "Substring miss")]
        for p, level, c, name in groups:
            subset = data[(data.batch == b) & (data.proxy == p) & (data.level == level)].sort_values("k")
            require(len(subset) == 7, "prefix groups")
            other = p == "substring"
            band(ax, range(7), subset, c, f"{name} ({subset.denominator.iloc[-1]})",
                 marker="." if other else "o", ls="--" if other else "-", shade=not other)
        budget_axis(ax, POS)
        ax.set_ylim(-.025, 1.03)
        ax.set_title(title, loc="left")
        ax.legend(loc="upper right", fontsize=8.3)
    axes[0].set_ylabel("Original-order accuracy at $k$")
    fig.supxlabel("Closed-book errors  ·  Legend counts are denominators at k = 64  ·  Shading shows 95% intervals",
                  fontsize=9, color=GREY)
    export(fig, dest, "p0_coverage")

    data = pd.read_csv(out/"orders.csv")
    data = data[(data.dataset == "all") & (data.scope == "wrong")]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), layout="constrained")
    for ax, title, series in [
        (axes[0], "Within-question flips", [("original", "A_flip", "Original A", BLUE),
                                             ("added", "A_flip", "Added A", TEAL),
                                             ("original", "B_flip", "Original B", ORANGE),
                                             ("original", "eight_flip", "Original 8 orders", PURPLE)]),
        (axes[1], "Original accuracy minus alternative mean",
         [("original", "original_minus_other_A", "Original vs. other A", BLUE),
          ("added", "original_minus_other_A", "Added vs. other A", TEAL),
          ("original", "original_minus_B", "Original vs. B", ORANGE)])]:
        for i, (batch, metric, caption, color) in enumerate(series):
            part = data[(data.batch == batch) & (data.metric == metric) & (data.k >= 2)].sort_values("k")
            band(ax, [POS[1:].index(k) for k in part.k], part, color, caption, "os^D"[i],
                 "-" if i <= 1 else "--")
        ax.set_title(title, loc="left")
        budget_axis(ax, POS[1:])
        ax.legend(loc="upper left", fontsize=8.3)
    axes[0].set_ylim(0, .29)
    axes[0].set_ylabel("Share of closed-book errors")
    axes[1].set_ylim(-.036, .057)
    axes[1].axhline(0., color=NAVY, lw=.8)
    axes[1].set_ylabel("Paired difference")
    fig.supxlabel("A has two orders at k = 2 and four at larger k  ·  Shading shows 95% intervals",
                  fontsize=9, color=GREY)
    export(fig, dest, "p0_orders")


if __name__ == "__main__":
    _, root = roots(sys.argv[1])
    p0_figures(root, Path(sys.argv[2]) if len(sys.argv) > 2 else root)
