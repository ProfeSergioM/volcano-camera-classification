#!/usr/bin/env python3
"""Figure: new-camera learning curve (figures/fig_newcamera.pdf).

A head trained on the other nineteen views plus a growing number of labelled images of the left-out view
(sampled by whole hours) is evaluated on a fixed test set: the hours of that view left after the largest
sample (scheme S9, scripts/new_camera.py --seeds 3 --nested). Contrafuerte is left out of every point
because its record is too short for that sample. Thin lines: individual views (mean of three draws);
thick line and band: mean over views and its range over the three draws.
Data: figures/src/data/newcamera_curve_nested.csv (results/new_camera/curve_seeds_nested.csv). Run from the
repo root:
  python figures/src/fig_newcamera.py
"""
import pathlib
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "fig_newcamera"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7.5,
                     "axes.linewidth": 0.8, "pdf.fonttype": 42})
NS = [0, 25, 50, 100, 200, 400]
PANELS = [("f1_macro", "Macro-F1", 1, (0.2, 1.02)),
          ("act_recall", "Activity recall", 1, (0.28, 1.02)),
          ("false_alarm", "False alarms (%)", 100, (0, 60))]
COL = "#0072b2"


def main():
    c = pd.read_csv(HERE / "data" / "newcamera_curve_nested.csv")
    x = np.arange(len(NS))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
    for ax, (key, label, k, ylim), tag in zip(axes, PANELS, "abc"):
        per_view = c.groupby(["view_id", "n_own_per_class"])[key].mean().unstack().reindex(columns=NS)
        for _, row in per_view.iterrows():
            ax.plot(x, k * row.values, color="#bbbbbb", lw=0.5, zorder=1)
        by_seed = c.groupby(["seed", "n_own_per_class"])[key].mean().unstack().reindex(columns=NS) * k
        ax.fill_between(x, by_seed.min().values, by_seed.max().values, color=COL, alpha=0.25, lw=0, zorder=2)
        ax.plot(x, by_seed.mean().values, color=COL, lw=1.8, marker="o", ms=3.5, zorder=3)
        ax.set_xticks(x); ax.set_xticklabels([str(n) for n in NS])
        ax.set_xlabel("Labelled images per class")
        ax.set_ylabel(label); ax.set_ylim(*ylim)
        ax.grid(lw=0.3, color="#dddddd")
        ax.set_title(f"({tag})", loc="left", fontsize=8, fontweight="bold")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("saved", OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
