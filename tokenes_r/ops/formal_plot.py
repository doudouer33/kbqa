"""Plot a completed formal FRAMES-dev quality–cost curve."""

import argparse
import json
from pathlib import Path

METRICS = ("acc", "em", "f1")


def plot_curve(run):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    rows = summary["budgets"]
    if not summary["complete"]:
        raise ValueError("Cannot plot an incomplete formal quality–cost curve")
    _, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    inputs = [row["input_tokens"] for row in rows]
    for metric in METRICS:
        values = [row[metric] * 100 for row in rows]
        line, = axis.plot(inputs, values, marker="o", label=metric.upper())
        bounds = [row[f"{metric}_ci95"] for row in rows]
        axis.fill_between(inputs, [lo * 100 for lo, _ in bounds], [hi * 100 for _, hi in bounds],
                          color=line.get_color(), alpha=0.15)
    for row in rows:
        axis.annotate(f"k={row['k']}", (row["input_tokens"], 100 * row["acc"]),
                      xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8)
    axis.set_xscale("log")
    axis.set(xlabel="Mean actual Reader input tokens per question (log scale)",
             ylabel="Score (%)", title="FRAMES-dev · Qwen2.5-14B-Instruct")
    axis.legend()
    axis.grid(alpha=0.25)
    plt.savefig(run / "quality_cost.png", dpi=180)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    plot_curve(parser.parse_args().run)


if __name__ == "__main__":
    main()
