"""Render the committed charts using only saved measurements."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPORTS = Path("reports")
colors = ["#12665c", "#b54c22"]
tasks = ("sentence", "aspect")


def figure():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    for ax, task in zip(axes, tasks):
        ax.set_title(task.capitalize(), loc="left", weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    return fig, axes


def plot():
    fig, axes = figure()
    for ax, task in zip(axes, tasks):
        history = json.loads((REPORTS / f"{task}.json").read_text())
        epochs = [r["epoch"] for r in history]
        for split, color in zip(("train", "valid"), colors):
            ax.plot(epochs, [r[f"{split}_loss"] for r in history],
                    marker="o", color=color, label=split.capitalize())
        ax.set(xticks=epochs, xlabel="Epoch", ylabel="Cross-entropy")
        ax.legend(frameon=False)
    fig.savefig(REPORTS / "loss.png", dpi=160)

    metrics = json.loads((REPORTS / "metrics.json").read_text())
    fig, axes = figure()
    for ax, task in zip(axes, tasks):
        scores = [metrics[task][k]["macro_f1"] for k in
                  ("majority", "tfidf", "initial", "tuned")]
        bars = ax.bar(["Majority", "TF-IDF", "Initial", "Tuned"], scores,
                      color=["#93aaa9", "#93aaa9", "#93aaa9", colors[0]])
        ax.bar_label(bars, fmt="%.3f", padding=4)
        ax.set(ylim=(0, 1), ylabel="Test macro F1")
    fig.savefig(REPORTS / "comparison.png", dpi=160)


if __name__ == "__main__":
    plot()
