"""Render the aggregate notebook 06 results without accessing the dataset."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    results = Path(__file__).resolve().parents[1] / "results"
    scores = json.loads((results / "scores.json").read_text(encoding="utf-8"))
    pooled = scores["pooled_oof"]
    navy, muted, teal = "#102d47", "#52697e", "#00776d"
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.65), dpi=160)
    fig.subplots_adjust(left=.103, right=.96, bottom=.18, top=.76, wspace=.44)
    fig.text(.035, .905, "Activity recognition on held-out participants",
             color=navy, fontsize=17, weight="bold")
    fig.text(.035, .845, "Notebook 06    /    5 subject groups    /    276,276 validation predictions",
             color=muted, fontsize=10)
    for ax, title in [(left, "Pooled macro-F1"), (right, "Macro-F1 by validation fold")]:
        ax.set_title(title, loc="left", fontsize=11, weight="bold", color=navy, pad=9)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=muted, pad=6, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="x" if ax is left else "y", color="#e1e9f0")
    for y, (name, value) in enumerate(reversed(list(pooled.items()))):
        color = teal if name == "Calibrated" else navy if name == "Blend" else "#527b9c"
        left.hlines(y, .60, value, lw=2, color=color)
        left.scatter(value, y, color=color, s=46, zorder=3)
        left.text(value + .0025, y, f"{value:.4f}", va="center", fontsize=9, color=color)
    left.set_yticks(range(len(pooled)), list(reversed(pooled)))
    left.set_xticks([.60, .62, .64, .66])
    left.set(xlim=(.60, .678), ylim=(-.6, 6.6))
    for idx, (name, color, marker) in enumerate([
        ("E7", "#245997", "o"), ("E10", "#b05118", "s"), ("E15", teal, "^")
    ]):
        right.scatter(np.arange(5) + (idx - 1) * .16, scores["by_fold"][name],
                      s=52, color=color, marker=marker, label=name)
    right.set_xticks(range(5), [f"Fold {n}" for n in range(5)])
    right.set_yticks([.58, .60, .62, .64, .66, .68, .70])
    right.set(xlim=(-.45, 4.45), ylim=(.575, .705))
    right.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.12),
                 frameon=False, fontsize=9, handletextpad=.3)
    target = results / "figures" / "validation.png"
    target.parent.mkdir(exist_ok=True)
    fig.savefig(target, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
