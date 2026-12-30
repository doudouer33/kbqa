"""Generate the prespecified P1 comparisons. Only curves and aggregates leave the local run."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from .common import DATASETS, SEEDS, roots
from .config import GROUPS, REFERENCES
from .evaluate import read_oof
from .plots import (BLUE, GREY, NAVY, NAMES, ORANGE, PURPLE, TEAL, export, plt)

COLORS = {"E0": BLUE, "E1": "#aa7b11", "E2": PURPLE, "E3": TEAL, "E4": ORANGE,
          "constant": "#81869b", "identity": "#35404d", "E1-65": "#268aaf", "E4+C": "#914355"}
LABELS = {"constant": "Constant", "identity": "Dataset rate", "shuffle_mean": "Shuffled E4 (mean)"}


def paired_figure(out, dest):
    df = pd.read_csv(out/"paired.csv")
    df = df[(df.dataset == "all") & (df.metric == "within")].reset_index(drop=True)
    names = [f"{r.left}  −  {LABELS.get(r.right, r.right)}" for r in df.itertuples()]
    fig, (ax, text) = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True,
                                   gridspec_kw={"width_ratios": [2.4, 1]}, layout="constrained")
    xlim = min(-.01, df.low.min()-.012), max(.01, df.high.max()+.012)
    ax.set_xlim(*xlim)
    ax.set_ylim(len(df)-.5, -.5)
    ax.grid(False, axis="y")
    ax.axvline(0, color=NAVY, ls="--", lw=.9)
    ax.set_yticks(np.arange(len(df)), names)
    ax.set_xlabel("Difference in within-dataset, within-fold AUROC")
    ax.set_title("Paired differences", loc="left")
    text.axis("off")
    text.set_title("Estimate   [95% interval]", loc="left")
    for i, row in df.iterrows():
        color = ORANGE if row.primary else (TEAL if row.right == "shuffle_mean" else BLUE)
        if row.primary:
            ax.axhspan(i-.43, i+.43, color="#fff4ea")
        ax.plot([row.low, row.high], [i, i], lw=2.2, c=color)
        ax.scatter(row.value, i, c=color, s=50 if row.primary else 34, marker="D" if row.primary else "o",
                   edgecolor="white", lw=.7, zorder=5)
        text.text(.01, i, f"{row.value:+.4f}  [{row.low:+.4f}, {row.high:+.4f}]",
                  va="center", fontsize=9, fontfamily="DejaVu Sans Mono", color=color)
    fig.supxlabel("Orange marks the sole primary contrast. Green compares E4 with the mean metric of 20 shuffles.",
                  fontsize=9, color=GREY)
    export(fig, dest, "p1_paired")


def dataset_figure(out, dest):
    data = pd.read_csv(out/"metrics.csv")
    base = data[data.method == "E0"].set_index("dataset")
    groups = [*DATASETS, "macro", "all"]
    methods = [*GROUPS, "shuffle_mean", *REFERENCES]
    values = data.pivot(index="method", columns="dataset", values="within").loc[methods, groups].to_numpy()
    fig, ax = plt.subplots(figsize=(10.6, 5.65), layout="constrained")
    ax.grid(False)
    width = max(.1, np.abs(values-.5).max()+.02)
    ax.imshow(values, cmap="RdBu", vmin=.5-width, vmax=.5+width, aspect="auto")
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=10,
                    color="white" if abs(value-.5) > .55*width else NAVY,
                    weight="bold" if methods[i] in ("E0", "E4") else "normal")
    ax.set_xticks(np.arange(len(groups)),
                  [f"{NAMES[d]}\nn={int(base.loc[d, 'n'])}\n{base.loc[d, 'prevalence']:.1%}"
                   for d in DATASETS]+["Macro\n5 datasets", "Within\n3,476 pairs"])
    ax.set_yticks(np.arange(len(methods)), [LABELS.get(m, m) for m in methods])
    ax.axvline(4.5, c="white", lw=3)
    ax.axhline(6.5, c="white", lw=3)
    ax.tick_params(length=0, pad=7)
    ax.xaxis.tick_top()
    ax.set_title("Same-fold AUROC by dataset  ·  closed-book errors only", loc="left", pad=15)
    fig.supxlabel("Column headers give sample sizes and positive rates. Blue exceeds 0.5 and red falls below it.\n"
                  "Macro weights datasets equally. Within weights same-dataset, same-fold pairs equally.",
                  fontsize=9, color=GREY)
    export(fig, dest, "p1_datasets")


def shuffle_figure(out, dest):
    df = pd.read_csv(out/"metrics.csv")
    df = df[df.dataset == "all"].set_index("method")
    shuffled = df.loc[[f"E4-shuffle-{s}" for s in SEEDS]]
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 4.4), layout="constrained")
    for ax, metric, title in zip(axes, ["within", "auroc"], ["Within AUROC", "Pooled AUROC"]):
        x = shuffled[metric].to_numpy()
        for m, color, ls in (("E0", BLUE, "--"), ("E4", ORANGE, "-"), ("shuffle_mean", TEAL, ":")):
            ax.axvline(df.loc[m, metric], c=color, ls=ls, label=LABELS.get(m, m))
        # Stack close points vertically without jittering the metric.
        spread = max(.01, np.ptp(np.r_[x, df.loc[["E0", "E4"], metric]]))
        lanes = []
        for v in sorted(x):
            lane = next((j for j, last in enumerate(lanes) if v-last > .023*spread), len(lanes))
            if lane == len(lanes):
                lanes.append(v)
            lanes[lane] = v
            ax.scatter(v, lane, facecolor=TEAL, edgecolor="white", lw=.7, s=55, zorder=4)
        ax.set_ylim(-.8, len(lanes)+.1)
        ax.set_yticks([])
        ax.set_title(f"{title}  ·  E0 {df.loc['E0', metric]:.4f}    E4 {df.loc['E4', metric]:.4f}    "
                     f"mean shuffle {x.mean():.4f}", loc="left")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    fig.suptitle("Each point is one of 20 rematchings of the same 671 questions", fontsize=10, color=GREY)
    export(fig, dest, "p1_shuffle")


def curve(ax, kind, y, pred, bins, methods, shuffles=False):
    if kind == "pr":
        ax.axhline(y.mean(), ls=":", color=GREY, lw=1.2)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
    else:
        ax.plot([0, 1], [0, 1], color=GREY, lw=1.2, ls="--")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed positive rate")
    for name in ([f"E4-shuffle-{s}" for s in SEEDS] if shuffles else [])+list(methods):
        control = name.startswith("E4-shuffle-")
        ref = name in REFERENCES
        strong = name in ("E0", "E4")
        attrs = dict(color=GREY if control else COLORS[name],
                     label=None if control else LABELS.get(name, name),
                     lw=.65 if control else (1.9 if strong else 1.15),
                     alpha=.18 if control else (1. if strong else .83), zorder=4 if strong else 2)
        if kind == "pr":
            precision, recall, _ = precision_recall_curve(y, pred[name])
            ax.step(recall, precision, where="post", **attrs)
        else:
            data = bins[bins.method == name].sort_values("bin")
            ax.plot(data.mean_score, data.observed, marker=None if control else ("x" if ref else "o"),
                    ls="none" if ref else "-", ms=4.3 if strong or ref else 3., **attrs)
    ax.set_xlim(-.02, 1.02)
    ax.set_ylim(-.02, 1.02)


def curve_figures(work, out, dest):
    _, ds, _, y, _, pred = read_oof(work)
    bins = pd.read_csv(out/"calibration.csv")
    for kind, title in (("pr", "Precision–recall"), ("calibration", "Reliability · 10 equal-frequency bins")):
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), sharey=True, layout="constrained")
        for i, (ax, methods) in enumerate(zip(axes, [("E1", "E2", "E3", "E0", "E4"),
                                                    ("constant", "identity", "E1-65", "E4+C", "E4")])):
            curve(ax, kind, y, pred, bins[bins.dataset == "all"], methods, shuffles=bool(i))
            ax.set_title("Main methods" if i == 0 else "Additional methods and controls", loc="left")
            ax.legend(loc="upper right" if kind == "pr" else "upper left", ncol=2, fontsize=8.4,
                      columnspacing=1.2, handlelength=1.5, frameon=True, framealpha=.91, edgecolor="none")
        fig.suptitle(f"{title}  ·  671 out-of-fold predictions  ·  base rate {y.mean():.1%}",
                     weight="bold", fontsize=12)
        fig.supxlabel("Thin gray curves show the 20 separately fitted shuffles." +
                      (" The dotted line marks prevalence." if kind == "pr" else
                       " Ties are ordered by question key."), fontsize=9, color=GREY)
        export(fig, dest, "p1_"+kind)
    fig, axes = plt.subplots(2, 5, figsize=(14.3, 5.9), sharex=True, sharey=True, layout="constrained")
    for j, d in enumerate(DATASETS):
        mask = ds == d
        for i, kind in enumerate(("pr", "calibration")):
            ax = axes[i, j]
            curve(ax, kind, y[mask], {m: p[mask] for m, p in pred.items()},
                  bins[bins.dataset == d], ["E1", "E2", "E3", "E0", "E4"])
            if j:
                ax.set_ylabel("")
            if i == 0:
                ax.set_title(f"{NAMES[d]}  ·  {mask.sum()} / {y[mask].mean():.1%}", fontsize=10)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=5)
    fig.suptitle("Dataset curves  ·  sample size / positive rate  ·  small calibration bins are descriptive",
                 fontsize=11)
    export(fig, dest, "p1_by_dataset")


def draw(work, out, dest):
    paired_figure(out, dest)
    dataset_figure(out, dest)
    shuffle_figure(out, dest)
    curve_figures(work, out, dest)


if __name__ == "__main__":
    work, out = roots(sys.argv[1])
    draw(work, out, Path(sys.argv[2]) if len(sys.argv) > 2 else out)
