#!/usr/bin/env python3
"""Figure: external validation on the Klyuchevskoy dataset (figures/fig_external.pdf).

KLYU2017 classes (Korolev et al. 2021) mapped to the operational groups, removal of the timestamp banner
(top 10% of each image) and the unchanged recipe: frozen DINOv2 ViT-S/14 features, MLP head (linear probe
as reference), five-fold cross-validation grouped by acquisition day. Example images are downsized copies
from KLYU2017_labelled. Run from the repo root:  python figures/src/fig_external.py
"""
import pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "fig_external"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7,
                     "pdf.fonttype": 42})
GROUP = {"nv": ("#d5e1ec", "#4f7396"), "q": ("#d6ebd0", "#4f8a45"), "act": ("#f8d9c0", "#c0602a")}
DATA_BG, DATA_EC = "#f4f4f4", "#666666"
REC_BG, REC_EC = "#eef3f8", "#4f7396"


def arrow(ax, p0, p1, lw=1.1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9, lw=lw, color="#333333",
                                 shrinkA=0, shrinkB=0))


def box(ax, x, y, w, h, fc, ec, lw=1.0, r=0.05):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))


def main():
    W, H = 7.0, 2.35
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_axis_off()

    box(ax, 0.04, 0.06, 3.98, 2.0, DATA_BG, DATA_EC, lw=0.8, r=0.08)
    box(ax, 4.12, 0.06, 2.84, 2.0, REC_BG, REC_EC, lw=0.8, r=0.08)
    ax.text(2.03, 2.15, "KLYU2017, Klyuchevskoy: 15,000 daytime images in three classes",
            ha="center", va="center", fontsize=7, fontweight="bold", color=DATA_EC)
    ax.text(5.54, 2.15, "Same recipe as for the OVDAS views", ha="center", va="center", fontsize=7,
            fontweight="bold", color=REC_EC)

    # (1) class examples -> operational groups
    rows = [("clear", "q", "Visible without\nactivity"), ("active", "act", "Visible with\nactivity"),
            ("unclear", "nv", "Not visible")]
    ih, iw = 0.56, 0.56 * 4 / 3
    for k, (cls, g, gname) in enumerate(rows):
        y = 1.40 - k * 0.64
        img = np.asarray(Image.open(HERE / "data" / f"klyu_{cls}.jpg").convert("RGB"))
        ax.imshow(img, extent=[0.12, 0.12 + iw, y, y + ih], zorder=2)
        ax.add_patch(Rectangle((0.12, y), iw, ih, fc="none", ec="#333333", lw=0.5, zorder=3))
        ax.text(0.12 + iw + 0.08, y + ih / 2, cls, ha="left", va="center", fontsize=7.5, style="italic")
        arrow(ax, (1.42, y + ih / 2), (1.66, y + ih / 2))
        box(ax, 1.70, y + 0.06, 0.95, ih - 0.12, GROUP[g][0], GROUP[g][1], lw=1.0)
        ax.text(2.175, y + ih / 2, gname, ha="center", va="center", fontsize=6.6, linespacing=1.0)
    ax.text(2.175, 1.98, "Operational group", ha="center", va="center", fontsize=6.6, color="#444444")

    # (2) banner removal
    x2, w2 = 2.90, 1.02
    h2 = w2 * 3 / 4
    y2 = 0.62
    img = np.asarray(Image.open(HERE / "data" / "klyu_active.jpg").convert("RGB"))
    ax.imshow(img, extent=[x2, x2 + w2, y2, y2 + h2], zorder=2)
    ax.add_patch(Rectangle((x2, y2 + 0.9 * h2), w2, 0.1 * h2, fc="#d62728", ec="none", alpha=0.45, zorder=3,
                           hatch="////"))
    ax.add_patch(Rectangle((x2, y2), w2, h2, fc="none", ec="#333333", lw=0.5, zorder=4))
    ax.plot([x2, x2 + w2], [y2 + 0.9 * h2] * 2, color="#d62728", lw=1.0, ls=(0, (3, 2)), zorder=4)
    ax.text(x2 + w2 / 2, y2 + h2 + 0.07, "Timestamp banner", ha="center", va="bottom", fontsize=7,
            fontweight="bold")
    ax.text(x2 + w2 / 2, y2 - 0.06, "top 10% removed\nbefore feature extraction", ha="center", va="top",
            fontsize=6.3, linespacing=1.05)
    arrow(ax, (x2 + w2 + 0.05, y2 + h2 / 2), (4.24, y2 + h2 / 2))

    # (3) recipe chain
    yc = y2 + h2 / 2
    steps = [("Frozen DINOv2\nViT-S/14\nfeatures", "768-d vector"),
             ("MLP head", "linear probe\nas reference"),
             ("5-fold CV\ngrouped\nby day", "accuracy and\nmacro-F1")]
    bw, gap = 0.80, 0.13
    for i, (title, sub) in enumerate(steps):
        x = 4.26 + i * (bw + gap)
        box(ax, x, yc - 0.42, bw, 0.84, "white", REC_EC, lw=1.2, r=0.05)
        ax.text(x + bw / 2, yc + 0.14, title, ha="center", va="center", fontsize=6.4, fontweight="bold",
                linespacing=1.0)
        ax.text(x + bw / 2, yc - 0.24, sub, ha="center", va="center", fontsize=6.0, linespacing=1.0,
                color="#444444")
        if i < 2:
            arrow(ax, (x + bw + 0.02, yc), (x + bw + gap - 0.02, yc))
    ax.text(5.54, yc - 0.62, "compared with the accuracy\nreported by Korolev et al. (2021)", ha="center",
            va="top", fontsize=6.3, linespacing=1.05)

    fig.savefig(OUT.with_suffix(".pdf"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("saved", OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
