"""Plot only audited aggregate data. Run in the existing matplotlib environment."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

NAMES = {"nq": "NQ", "triviaqa": "TriviaQA", "hotpotqa": "HotpotQA",
         "musique": "MuSiQue", "frames": "FRAMES-dev"}
INK, TEAL, BLUE = "#142943", "#00786D", "#4658AE"


def plot(out):
    stats = json.loads((out / "metrics.json").read_text())
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#BCC9D3", "axes.titleweight": "bold", "font.size": 11})
    def data(scope, field):
        return np.array([[r[field] for r in stats if r["dataset"] == d and r["scope"] == scope
                          and r["k"] != "all"] for d in NAMES])

    k = data("bm25", "k")[0]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    tokens = data("bm25", "reader_tokens")
    for i, (ax, name) in enumerate(zip(axes.flat, [*NAMES.values(), "Equal-weight mean"])):
        ax.set_title(name, loc="left")
        ax.grid(axis="y", color="#DDE5EC", linewidth=.7)
        for field, color, style, label in [("string_acc", BLUE, "--o", "String Acc"),
                                           ("semantic_acc", TEAL, "-D", "Semantic Acc")]:
            rates = data("bm25", field)
            x, y = (tokens[i], rates[i]) if i < 5 else (tokens.mean(0), rates.mean(0))
            ax.plot(x, y, style, color=color, linewidth=2, markersize=5,
                    markerfacecolor="white" if field == "string_acc" else color, label=label)
        ax.set_xscale("log")
        ax.set_xticks(x, labels=k)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.margins(y=.2, x=.07)
        ax.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
        ax.text(.02, .025, f"{x[0]:,.0f} – {x[-1]:,.0f} tokens", transform=ax.transAxes,
                fontsize=9, color="#53667A")
    fig.suptitle("V6   /   Accuracy at original BM25 order", x=.06, ha="left", fontsize=19, weight="bold")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper right",
               ncol=2, frameon=False, bbox_to_anchor=(.98,.99))
    fig.supxlabel("Budget k at mean Reader input token cost (log scale)   ·   200 questions per dataset",
                  fontsize=11, y=.025)
    fig.tight_layout(rect=[0, .06, 1, .94], pad=1.5)
    fig.savefig(out / "V6_JUDGE_COST.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 5, figsize=(14, 5.5), sharex=True, sharey=True)
    value, lo, hi = [100*data("all_orders", f) for f in ("delta", "ci_low", "ci_high")]
    for i, (ax, name) in enumerate(zip(axes, NAMES.values())):
        ax.set_title(name, pad=11)
        ax.set_yticks(range(len(k)), labels=[f"k={v}" for v in k])
        ax.grid(axis="y", color="#DDE5EC", linewidth=.7)
        ax.axvline(0, color="#758594", linestyle="--", linewidth=1)
        ax.errorbar(value[i], range(len(k)), xerr=[value[i]-lo[i], hi[i]-value[i]],
                    fmt="o", color=TEAL, capsize=3, linewidth=1.8)
    axes[0].invert_yaxis()
    fig.suptitle("V6   /   Semantic Acc minus String Acc", x=.06, ha="left", fontsize=19, weight="bold")
    fig.supxlabel("Percentage points   ·   All orders   ·   95% paired bootstrap intervals clustered by question",
                  y=.03, fontsize=11)
    fig.tight_layout(rect=[0, .07, 1, .94], pad=1.2)
    fig.savefig(out / "V6_JUDGE_DELTA.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
