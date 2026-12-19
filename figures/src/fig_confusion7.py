#!/usr/bin/env python3
"""Figure: class-level confusion matrix with scheme S7 at every view (figures/fig_confusion7.pdf).

Out-of-fold predictions of the real frames of the twenty views, pooled over the network (DINOv2 ViT-S/14
features, MLP head, five-fold CV grouped by view and hour). Cells show the percentage of each true class;
red lines separate the three operational groups.
Data: figures/src/data/class_confusion_S7.csv (from scripts/evaluate_deployed.py --scheme S7). Run from the
repo root:
  python figures/src/fig_confusion7.py
"""
import pathlib
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "fig_confusion7"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7.5,
                     "axes.linewidth": 0.8, "pdf.fonttype": 42})
KEYS = ["no_visibility", "cloudy", "day_no_activity", "night_no_activity", "day_degassing",
        "day_ash_emission", "night_activity"]
NAMES = ["No visibility", "Cloudy", "Day, no activity", "Night, no activity", "Day, degassing",
         "Day, ash emission", "Night, activity"]


def main():
    cm = pd.read_csv(HERE / "data" / "class_confusion_S7.csv", index_col=0).reindex(index=KEYS, columns=KEYS,
                                                                                     fill_value=0)
    n = cm.sum(1).values
    p = 100 * cm.values / n[:, None]
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    ax.imshow(p, cmap="Blues", vmin=0, vmax=100)
    for i in range(7):
        for j in range(7):
            v = p[i, j]
            if cm.values[i, j] == 0:
                continue
            s = f"{v:.1f}" if v >= 0.05 else "<0.1"
            ax.text(j, i, s, ha="center", va="center", fontsize=6.8,
                    color="white" if v > 50 else "#1a1a1a", fontweight="bold" if i == j else "normal")
    for b in (1.5, 3.5):
        ax.axhline(b, color="#d62728", lw=1.0); ax.axvline(b, color="#d62728", lw=1.0)
    ax.set_xticks(range(7)); ax.set_xticklabels(NAMES, rotation=35, ha="right", fontsize=6.8)
    ax.set_yticks(range(7)); ax.set_yticklabels([f"{a} ({b:,})" for a, b in zip(NAMES, n)], fontsize=6.8)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class (number of frames)")
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("saved", OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
