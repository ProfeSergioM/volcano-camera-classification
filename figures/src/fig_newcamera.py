#!/usr/bin/env python3
"""Figure: new-camera learning curve (figures/fig_newcamera.pdf).

A head trained on the other nineteen views plus a growing number of labelled images of the left-out view
(sampled by whole hours) is evaluated on the remaining hours of that view (scheme S9). Thin lines: individual
views; thick line: mean over views; dashed line: per-camera heads under cross-validation. The 400-label point
(open marker) excludes Contrafuerte and uses a smaller test set.
Data: figures/src/data/newcamera_curve.csv (from scripts/new_camera.py,
results/new_camera/curve.csv). Run from the repo root:
  python figures/src/fig_newcamera.py
"""
import csv
import pathlib
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "fig_newcamera"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7.5,
                     "axes.linewidth": 0.8, "pdf.fonttype": 42})
NS = [0, 25, 50, 100, 200, 400]
PANELS = [("f1_macro", "Macro-F1", 1, 0.911, (0.45, 1.02)),
          ("act_recall", "Activity recall", 1, 0.962, (0.28, 1.02)),
          ("false_alarm", "False alarms (%)", 100, 2.0, (0, 50))]
COL = "#0072b2"


def main():
    per = defaultdict(dict)
    for r in csv.DictReader(open(HERE / "data" / "newcamera_curve.csv", encoding="utf-8")):
        per[r["vista"]][int(r["n_propias_por_clase"])] = r
    x = np.arange(len(NS))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
    for ax, (key, label, k, ref, ylim), tag in zip(axes, PANELS, "abc"):
        cols = []
        for v, d in per.items():
            ys = [k * float(d[n][key]) if n in d and d[n][key] != "" else np.nan for n in NS]
            cols.append(ys)
            ax.plot(x, ys, color="#bbbbbb", lw=0.5, zorder=1)
        m = np.nanmean(np.array(cols, float), axis=0)
        ax.plot(x[:-1], m[:-1], color=COL, lw=1.8, marker="o", ms=3.5, zorder=3)
        ax.plot(x[-2:], m[-2:], color=COL, lw=1.8, ls=(0, (2, 1.5)), zorder=3)
        ax.plot(x[-1], m[-1], marker="o", ms=4.5, mfc="white", mec=COL, mew=1.4, zorder=4)
        ax.axhline(ref, color="black", lw=0.9, ls=(0, (4, 2)), zorder=2)
        ax.set_xticks(x); ax.set_xticklabels([str(n) for n in NS])
        ax.set_xlabel("Labelled images per class")
        ax.set_ylabel(label); ax.set_ylim(*ylim)
        ax.grid(lw=0.3, color="#dddddd")
        ax.set_title(f"({tag})", loc="left", fontsize=8, fontweight="bold")
    axes[0].text(-0.1, 0.92, "per-camera head", fontsize=6.3, va="bottom")
    axes[2].text(-0.1, 2.6, "per-camera head", fontsize=6.3, va="bottom", ha="left")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("saved", OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
