"""Render the complete old/new G1 recall and answer hit curves."""

import argparse
import json
from pathlib import Path


def plot(root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (root / "20231101.en-direct/summary.json").open() as stream:
        old = json.load(stream)
    with (root / "summary.json").open() as stream:
        new = json.load(stream)
    if old["budget_grid"] != new["budget_grid"]:
        raise ValueError("Both snapshots must use the same budget grid")
    budgets = new["budget_grid"]
    x = list(range(len(budgets)))
    datasets = [("nq", "NQ"), ("triviaqa", "TriviaQA"), ("hotpotqa", "HotpotQA"),
                ("musique", "MuSiQue"), ("frames", "FRAMES-dev")]
    metrics = [("evidence_micro", "Evidence recall (%)"), ("answer_hit_rate", "Answer hit rate (%)")]
    fig, axes = plt.subplots(2, 5, figsize=(16, 6), sharex=True, sharey=True)
    series = [(old, "20231101.en (direct titles)", "#676a74", "s", "--"),
              (new, "TFDS 20230601.en", "#275faf", "o", "-")]
    for column, (dataset, name) in enumerate(datasets):
        axes[0, column].set_title(name)
        for row, (metric, ylabel) in enumerate(metrics):
            axis = axes[row, column]
            for data, label, color, marker, style in series:
                results = data["datasets"][dataset]["curve"]
                axis.plot(x, [100 * results[str(k)][metric] for k in budgets],
                          label=label, color=color, marker=marker, linestyle=style, markersize=4)
            axis.set_xticks(x)
            axis.set_xticklabels([str(k) for k in budgets], fontsize=8)
            axis.set_ylim(0, 100)
            axis.grid(axis="y", color="#d9dbe0", linewidth=0.7)
            if column == 0:
                axis.set_ylabel(ylabel)
            if row == 1:
                axis.set_xlabel("BM25 prefix k")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", frameon=False, ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(root / "curves.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostic", type=Path)
    plot(parser.parse_args().diagnostic)
