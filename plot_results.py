import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = Path("figures")
out.mkdir(exist_ok=True)

df = pd.read_csv("results/benchmark_summary.csv")

methods = [
    "majority",
    "propensity",
    "local_context",
    "BiLSTM"
]

names = [
    "Majority class",
    "Amino acid propensity",
    "Local context",
    "BiLSTM"
]

colors = [
    "#bfc9d4",
    "#829bb2",
    "#446b8e",
    "#087f78"
]

splits = ["cb513", "ts115", "casp12"]

fig, ax = plt.subplots(figsize=(9, 5))

x = np.arange(len(splits))
width = 0.19

for i, method in enumerate(methods):

    values = [
        df.loc[
            (df.dataset == s) & (df.model == method),
            "Q3_accuracy"
        ].iloc[0] * 100
        for s in splits
    ]

    bars = ax.bar(
        x + (i - 1.5) * width,
        values,
        width,
        label=names[i],
        color=colors[i]
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        fontsize=8,
        padding=2
    )

ax.set_xticks(x, ["CB513", "TS115", "CASP12"])
ax.set_ylabel("Q3 accuracy (%)")
ax.set_ylim(0, 100)
ax.set_title("Protein secondary structure prediction")
ax.legend(loc="upper center", ncol=2, frameon=False)
ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig(out / "benchmark_comparison.png", dpi=250)
plt.close(fig)

history = json.loads(
    Path("results/training_history.json").read_text()
)

epochs = [r["epoch"] for r in history]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for split, color in [
    ("train", "#446b8e"),
    ("validation", "#087f78")
]:
    axes[0].plot(
        epochs,
        [r[split]["loss"] for r in history],
        marker="o",
        label=split,
        color=color
    )

    axes[1].plot(
        epochs,
        [
            r[split]["Q3_accuracy"] * 100
            for r in history
        ],
        marker="o",
        label=split,
        color=color
    )

axes[0].set_ylabel("Cross-entropy loss")
axes[1].set_ylabel("Q3 accuracy (%)")

for ax in axes:
    ax.set_xlabel("Epoch")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig(out / "learning_curves.png", dpi=250)
plt.close(fig)

results = json.loads(
    Path("results/benchmark_metrics.json").read_text()
)

fig, axes = plt.subplots(1, 3, figsize=(11, 4))

for ax, split in zip(axes, splits):

    matrix = np.array(
        results[split]["models"]["BiLSTM"][
            "confusion_matrix"
        ],
        dtype=float
    )

    matrix /= matrix.sum(
        axis=1, keepdims=True
    ).clip(min=1)

    ax.imshow(
        matrix,
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    for i in range(3):
        for j in range(3):
            ax.text(
                j, i,
                f"{matrix[i, j]:.0%}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[i, j] > 0.5
                    else "black"
                )
            )

    ax.set_xticks(range(3), ["H", "E", "C"])
    ax.set_yticks(range(3), ["H", "E", "C"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Experimental")
    ax.set_title(split.upper())

fig.tight_layout()
fig.savefig(out / "confusion_matrices.png", dpi=250)
plt.close(fig)

print("Three scientific figures generated.")
