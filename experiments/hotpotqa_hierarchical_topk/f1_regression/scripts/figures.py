"""Static plots of the offline results."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import CLASSES
from policies import DYNAMIC, ORACLE, SHUFFLE, TYPE_RULE, points

BLUE, GREEN, ORANGE, PURPLE, GRAY = "#176fa5", "#198565", "#be561a", "#8055a1", "#566471"
K_COLORS = ["#304d76", "#208078", "#67a47e", "#dfa53b", "#ac5474"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .24, "axes.axisbelow": True})


def save(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def loss_plot(history, directory):
    fig, ax = plt.subplots(figsize=(6.5, 4.0), layout="constrained")
    epochs = [row["epoch"] for row in history]
    ax.plot(epochs, [row["train_bce"] for row in history], "o-", color=BLUE, label="Train")
    validation = [row["validation_bce"] for row in history]
    ax.plot(epochs, validation, "s-", color=ORANGE, label="Validation")
    best = int(np.argmin(validation))
    ax.scatter(epochs[best], validation[best], marker="*", s=190, color=ORANGE, zorder=5, label="Frozen checkpoint")
    ax.set(xticks=epochs, xlabel="Epoch", ylabel="BCE loss", title="BERT Answer F1 regression")
    ax.legend()
    save(fig, directory, "training_validation_bce")


def budget_plot(directory, title, fixed, hull, results, epsilon=None, type_rows=None):
    fig, ax = plt.subplots(figsize=(10.2, 5.8), layout="constrained")
    fixed_xy = points(fixed)
    ax.plot(*zip(*fixed_xy), "o-", color=GRAY, linewidth=2, label="Adjacent fixed k", zorder=3)
    ax.plot(*zip(*hull), "--", color="#151d28", linewidth=1.5, label="Fixed k upper hull", zorder=4)
    for k, xy in zip(CLASSES, fixed_xy):
        ax.annotate(f"k={k}", xy, xytext=(5, 6 if k not in (2, 10) else -14), textcoords="offset points", color=GRAY)
    if epsilon is not None:
        ax.plot(*zip(*points(epsilon)), ".-", color=BLUE, linewidth=2, label="BERT epsilon sweep", zorder=5)
        offsets = {0.00: (5, 7), 0.05: (4, -16), 0.10: (5, -12), 0.20: (-18, 9), 0.30: (-12, 14)}
        annotated = []
        chosen = results[DYNAMIC]["epsilon"]
        for row in epsilon:
            x, y = points([row])[0]
            value = row["epsilon"]
            if value == chosen or value not in offsets:
                continue
            if any(abs(x - px) < 18 and abs(y - py) < .008 for px, py in annotated):
                continue
            annotated.append((x, y))
            ax.annotate(f"{value:.2f}", (x, y), xytext=offsets[value], textcoords="offset points", color=BLUE)
    if type_rows is not None:
        ax.scatter(*zip(*points(type_rows)), color=GREEN, alpha=.40, s=32, label="Type-aware rules (25)", zorder=2)
        frontier = sorted(set(points([row for row in type_rows if row["pareto_frontier"]])))
        ax.plot(*zip(*frontier), "D:", color=GREEN, markersize=4, linewidth=1.8,
                label="Type-aware Pareto frontier", zorder=3)
    dynamic = results[DYNAMIC]
    for method, label, color, marker, size in (
        (DYNAMIC, f"BERT selected ε={dynamic['epsilon']:.2f}", BLUE, "*", 210),
        (TYPE_RULE, "Selected type-aware rule", GREEN, "P", 95),
        (SHUFFLE, "Matched-distribution shuffle mean", PURPLE, "X", 74),
        (ORACLE, "Oracle-Candidate", ORANGE, "^", 80),
    ):
        (x, y), = points([results[method]])
        ax.scatter(x, y, label=label, c=color, s=size, marker=marker, edgecolor="white", linewidth=.65, zorder=7)
    ax.set(xlabel="Mean Context Tokens", ylabel="Mean Answer F1", title=f"{title} · F1 and retrieval context budget")
    ax.legend(loc="lower right", fontsize=8.5, framealpha=.96)
    save(fig, directory, "f1_vs_context_tokens")


def epsilon_plots(directory, sweep, selected):
    eps = [row["epsilon"] for row in sweep]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, key, label in ((axes[0, 0], "mean_f1", "Mean Answer F1"),
                           (axes[0, 1], "mean_context_tokens", "Mean Context Tokens")):
        ax.plot(eps, [row[key] for row in sweep], color=BLUE, linewidth=2)
        ax.set(ylabel=label)
    ax = axes[1, 0]
    ax.axhline(0, color=GRAY, linewidth=1)
    ax.plot(eps, [row["delta_f1_fixed_adjacent"] for row in sweep], color=BLUE, label="Adjacent fixed k", linewidth=2)
    ax.plot(eps, [row["delta_f1_fixed_upper_hull"] for row in sweep], "--", color=ORANGE, label="Fixed k upper hull")
    ax.set(ylabel="Same-budget ΔF1")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    proportions = [[row["selected_k_distribution"][str(k)] / sum(row["selected_k_distribution"].values())
                    for row in sweep] for k in CLASSES]
    ax.stackplot(eps, proportions, labels=[f"k={k}" for k in CLASSES], colors=K_COLORS)
    ax.set(ylabel="Share of questions", ylim=(0, 1))
    ax.legend(loc="center right", fontsize=8)
    for ax in axes.flat:
        ax.axvline(selected, color="#222222", linestyle=":", linewidth=1)
        ax.set(xlabel="ε", xlim=(min(eps), max(eps)))
    fig.suptitle("Validation · epsilon sweep")
    save(fig, directory, "epsilon_diagnostics")


def regression_plots(directory, actual, predicted, metrics):
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 7.6), layout="constrained")
    for j, (k, ax) in enumerate(zip(CLASSES, axes.flat)):
        ax.scatter(actual[:, j], predicted[:, j], color=BLUE, alpha=.23, s=13, edgecolors="none")
        ax.plot([0, 1], [0, 1], "--", color=GRAY, linewidth=1)
        pearson = metrics["per_k"][str(k)]["pearson"]
        label = f"Pearson r={pearson:.2f}" if pearson is not None else "Pearson undefined"
        ax.set(title=f"k={k} · {label}", xlim=(-.025, 1.025), ylim=(-.025, 1.025),
               xlabel="True Answer F1", ylabel="Predicted Answer F1")
    ax = axes.flat[-1]
    for j in np.linspace(0, len(predicted) - 1, 40, dtype=int):
        ax.plot(range(len(CLASSES)), predicted[j], color=BLUE, alpha=.10, linewidth=.8)
    q05, q95 = np.quantile(predicted, [.05, .95], axis=0)
    ax.fill_between(range(len(CLASSES)), q05, q95, color=BLUE, alpha=.13, label="5–95% (all questions)")
    ax.plot(predicted.mean(axis=0), "o-", color=BLUE, label="Predicted mean")
    ax.plot(actual.mean(axis=0), "s--", color=ORANGE, label="True mean")
    ax.set(title="Predicted curves · 40 evenly spaced QIDs", xlabel="Candidate k", ylabel="Answer F1",
           xticks=range(len(CLASSES)), xticklabels=CLASSES, ylim=(-.025, 1.025))
    ax.legend(fontsize=8)
    fig.suptitle("Validation · predicted versus observed Answer F1")
    save(fig, directory, "predicted_vs_true_f1")


def shuffle_plot(directory, title, actual, randomized):
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.5), layout="constrained")
    for ax, (key, label) in zip(axes, (("mean_f1", "Answer F1"), ("mean_context_tokens", "Context Tokens"),
                                       ("score", "F1-Cost Score"))):
        row = randomized["metrics"][key]
        lo, hi = row["randomization_interval_95"]
        a, b = actual[key], row["mean"]
        ax.hlines(1, lo, hi, color=PURPLE, linewidth=2, label="Shuffle 95% interval")
        ax.scatter([a, b], [0, 1], c=[BLUE, PURPLE], s=42, zorder=3)
        span = max(max(a, hi) - min(a, lo), 1e-3)
        ax.set(xlabel=label, yticks=[0, 1], yticklabels=["BERT", "Shuffle"], ylim=(-.45, 1.45),
               xlim=(min(a, lo) - span * .15, max(a, hi) + span * .15))
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"{title} · observed policy and shuffled assignments")
    save(fig, directory, "shuffle_comparison")
