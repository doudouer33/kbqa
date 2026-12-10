"""Plot the six audited V6 quality–cost curves with Matplotlib."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    if not summary["complete"] or any(r["scored"] != r["expected"] for r in summary["groups"]):
        parser.error("Plotting requires all audited observations")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, ScalarFormatter

    datasets = [("nq", "NQ"), ("triviaqa", "TriviaQA"), ("hotpotqa", "HotpotQA"),
                ("musique", "MuSiQue"), ("frames", "FRAMES-dev"), ("all", "Overall")]
    styles = [("acc", "Acc", "#0c5a81", "o", "-"), ("em", "EM", "#b6562e", "s", "--"),
              ("f1", "F1", "#287359", "^", "-.")]
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.9), sharex=True, sharey=True)
    for ax, (dataset, title) in zip(axes.flat, datasets):
        rows = sorted((r for r in summary["groups"] if r["dataset"] == dataset), key=lambda r: r["k"])
        x = [r["mean_input_tokens"] for r in rows]
        for field, label, color, marker, linestyle in styles:
            ax.plot(x, [r[field] for r in rows], label=label, color=color, marker=marker,
                    linestyle=linestyle, linewidth=1.7, markersize=4)
        for row in rows:
            ax.annotate(str(row["k"]), (row["mean_input_tokens"], row["acc"]),
                        xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8, color="#0c5a81")
        ax.set_title(title, loc="left", fontweight="semibold")
        ax.set_xscale("log")
        ax.set_xticks([100, 300, 1000, 3000, 10000])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(axis="y", alpha=0.22)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    peak = max(row[field] for row in summary["groups"] for field, *_ in styles)
    axes[0, 0].set_ylim(0, min(1, peak + 0.06))
    fig.suptitle("V6 Reader quality and input cost", x=0.07, y=0.97, ha="left", fontweight="semibold", fontsize=16)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.95, 0.972), frameon=False, ncol=3)
    fig.text(0.5, 0.07, "Mean input tokens per question (log scale)", ha="center", fontsize=11)
    fig.text(0.5, 0.033, "Labels on the Acc curve indicate BM25 passage budget k", ha="center", color="#435467", fontsize=9)
    fig.subplots_adjust(left=0.075, bottom=0.14, right=0.96, top=0.88, hspace=0.3, wspace=0.15)
    fig.savefig(args.run / "quality_cost.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
