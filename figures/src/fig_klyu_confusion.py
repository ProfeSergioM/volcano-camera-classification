#!/usr/bin/env python3
"""Figure: confusion matrix of the external validation on KLYU2017 (figures/fig_klyu_confusion.pdf).

Out-of-fold predictions of the MLP head on frozen DINOv2 ViT-S/14 features, top 10% of each image removed,
five-fold CV grouped by acquisition day (scripts/external_klyu.py, results/external_klyu/metrics_mlp_crop10.json).
Rows: true class; columns: predicted class; cells show the row percentage and the count.
Run from the repo root:  python figures/src/fig_klyu_confusion.py
"""
import pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = pathlib.Path(__file__).resolve().parent.parent / "fig_klyu_confusion"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7.5,
                     "pdf.fonttype": 42})
CLASSES = ["unclear\n(not visible)", "clear\n(visible, no act.)", "active\n(visible, activity)"]
CM = np.array([[4867, 74, 59], [28, 4686, 286], [12, 255, 4733]])


def main():
    p = CM / CM.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.2, 2.7))
    im = ax.imshow(p, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{100 * p[i, j]:.1f}%\n({CM[i, j]:,})", ha="center", va="center", fontsize=7,
                    color="white" if p[i, j] > 0.5 else "black", linespacing=1.1)
    ax.set_xticks(range(3)); ax.set_xticklabels(["unclear", "clear", "active"], fontsize=7)
    ax.set_yticks(range(3)); ax.set_yticklabels(CLASSES, fontsize=6.5)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.ax.tick_params(labelsize=6.5)
    fig.tight_layout()
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("saved", OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
