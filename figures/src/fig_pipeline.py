#!/usr/bin/env python3
"""Figure: feature extraction and per-camera classification of one frame (figures/fig_pipeline.pdf).

Frame -> resize (shorter side 256) + centre crop 224 -> 16x16 patches of 14 px -> frozen DINOv2 ViT-S/14 with
4 registers -> [CLS ; mean of patch tokens] = 768-d feature -> per-camera MLP head (768-256-K) -> class
probabilities -> class and operational group. Example frame: Villarrica/Pucon, day degassing (dataset 2.03).
Run from the repo root:  python figures/src/fig_pipeline.py
"""
import pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "fig_pipeline"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7,
                     "pdf.fonttype": 42})

C_CLS, C_REG, C_PATCH = "#d55e00", "#9e9e9e", "#0072b2"
FROZEN_BG, TRAIN_BG = "#eef3f8", "#fdf1e6"
FROZEN_EC, TRAIN_EC = "#4f7396", "#c0602a"


def arrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=9, lw=1.1, color="#333333"))


def box(ax, x, y, w, h, fc, ec, lw=1.0, r=0.05):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))


def main():
    W, H = 7.0, 2.25
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_axis_off()
    yc = 0.95                                            # vertical centre line of the pipeline

    # background bands
    box(ax, 0.04, 0.12, 4.86, 1.78, FROZEN_BG, FROZEN_EC, lw=0.8, r=0.08)
    box(ax, 5.00, 0.12, 1.96, 1.78, TRAIN_BG, TRAIN_EC, lw=0.8, r=0.08)
    ax.text(2.47, 1.99, "Frozen backbone, shared by all views: features computed once per image and stored",
            ha="center", va="center", fontsize=7, color=FROZEN_EC, fontweight="bold")
    ax.text(5.98, 1.99, "Trained for each camera", ha="center", va="center", fontsize=7, color=TRAIN_EC,
            fontweight="bold")

    # (1) input frame with centre crop
    img = Image.open(HERE / "data" / "example_frame.jpg").convert("RGB")
    fw, fh = 1.28, 0.72
    x1, y1 = 0.14, yc - fh / 2
    ax.imshow(np.asarray(img), extent=[x1, x1 + fw, y1, y1 + fh], zorder=2)
    cw = fw * (224 / (256 * 16 / 9)); ch = fh * 224 / 256
    ax.add_patch(Rectangle((x1 + (fw - cw) / 2, y1 + (fh - ch) / 2), cw, ch, fc="none", ec="white", lw=1.2,
                           ls=(0, (3, 2)), zorder=3))
    ax.text(x1 + fw / 2, y1 + fh + 0.07, "Camera frame", ha="center", va="bottom", fontsize=7, fontweight="bold")
    ax.text(x1 + fw / 2, y1 - 0.06, "resize (shorter side 256 px)\n+ centre crop 224 px", ha="center", va="top",
            fontsize=6.3, linespacing=1.05)
    arrow(ax, x1 + fw + 0.04, 1.62, yc)

    # (2) crop with 16x16 patch grid
    crop = img.crop(((img.width - img.height * 224 / 256) / 2, img.height * 16 / 256,
                     (img.width + img.height * 224 / 256) / 2, img.height * 240 / 256))
    s = 0.72; x2, y2 = 1.66, yc - s / 2
    ax.imshow(np.asarray(crop), extent=[x2, x2 + s, y2, y2 + s], zorder=2)
    for k in range(1, 16):
        ax.plot([x2 + k * s / 16] * 2, [y2, y2 + s], color="white", lw=0.35, alpha=0.8, zorder=3)
        ax.plot([x2, x2 + s], [y2 + k * s / 16] * 2, color="white", lw=0.35, alpha=0.8, zorder=3)
    ax.add_patch(Rectangle((x2, y2), s, s, fc="none", ec="#333333", lw=0.6, zorder=4))
    ax.text(x2 + s / 2, y2 + s + 0.07, "224 × 224 px", ha="center", va="bottom", fontsize=7, fontweight="bold")
    ax.text(x2 + s / 2, y2 - 0.06, "16 × 16 patches\nof 14 × 14 px", ha="center", va="top", fontsize=6.3,
            linespacing=1.05)
    arrow(ax, x2 + s + 0.04, 2.56, yc)

    # (3) frozen ViT
    x3, w3 = 2.60, 1.16
    box(ax, x3, yc - 0.42, w3, 0.84, "white", FROZEN_EC, lw=1.3, r=0.06)
    ax.text(x3 + w3 / 2, yc + 0.25, "DINOv2 ViT-S/14", ha="center", va="center", fontsize=7.5, fontweight="bold")
    ax.text(x3 + w3 / 2, yc + 0.09, "12 transformer blocks\n(frozen, not fine-tuned)", ha="center", va="center",
            fontsize=6.3, linespacing=1.05)
    # token strip: CLS, 4 registers, patches
    tw, ty = 0.042, yc - 0.27
    xs = x3 + 0.13
    cols = [C_CLS] + [C_REG] * 4 + [C_PATCH] * 9
    for i, c in enumerate(cols):
        xx = xs + i * (tw + 0.01) + (0.03 if i >= 1 else 0) + (0.03 if i >= 5 else 0)
        ax.add_patch(Rectangle((xx, ty), tw, 0.10, fc=c, ec="none"))
    ax.text(xs + 14 * (tw + 0.01) + 0.065, ty + 0.05, "…", ha="left", va="center", fontsize=7)
    ax.text(x3 + w3 / 2, ty - 0.04, "CLS · 4 registers · 256 patches", ha="center", va="top", fontsize=5.6)
    arrow(ax, x3 + w3 + 0.04, 3.92, yc)

    # (4) pooling into the 768-d feature
    x4 = 3.96
    ax.text(x4 + 0.45, yc + 0.47, "Feature vector", ha="center", va="bottom", fontsize=7, fontweight="bold")
    ax.add_patch(Rectangle((x4, yc + 0.20), 0.42, 0.13, fc=C_CLS, ec="none"))
    ax.add_patch(Rectangle((x4 + 0.46, yc + 0.20), 0.42, 0.13, fc=C_PATCH, ec="none"))
    ax.text(x4 + 0.21, yc + 0.165, "CLS\n384", ha="center", va="top", fontsize=6, linespacing=1.0)
    ax.text(x4 + 0.67, yc + 0.165, "mean of\npatches, 384", ha="center", va="top", fontsize=6, linespacing=1.0)
    ax.add_patch(Rectangle((x4, yc - 0.32), 0.88, 0.13, fc=C_CLS, ec="none"))
    ax.add_patch(Rectangle((x4 + 0.44, yc - 0.32), 0.44, 0.13, fc=C_PATCH, ec="none"))
    ax.add_patch(Rectangle((x4, yc - 0.32), 0.88, 0.13, fc="none", ec="#333333", lw=0.6))
    ax.text(x4 + 0.44, yc - 0.15, "concatenate", ha="center", va="bottom", fontsize=6, style="italic")
    ax.text(x4 + 0.44, yc - 0.36, "768 dimensions", ha="center", va="top", fontsize=6.3, fontweight="bold")
    ax.text(x4 + 0.44, yc - 0.52, "(registers discarded)", ha="center", va="top", fontsize=5.8, color="#666666")
    arrow(ax, x4 + 0.92, 5.10, yc)

    # (5) per-camera MLP head (stacked cards = one head per view)
    x5, w5, h5 = 5.14, 1.0, 0.98
    for k in (2, 1):
        box(ax, x5 + 0.05 * k, yc - h5 / 2 + 0.05 * k, w5, h5, "white", TRAIN_EC, lw=0.6, r=0.05)
    box(ax, x5, yc - h5 / 2, w5, h5, "white", TRAIN_EC, lw=1.3, r=0.05)
    ax.text(x5 + w5 / 2, yc + 0.34, "MLP head", ha="center", va="center", fontsize=7.5, fontweight="bold")
    ax.text(x5 + w5 / 2, yc + 0.20, "(one per view)", ha="center", va="center", fontsize=6.2)
    layers = ["standardize", "linear 768→256", "ReLU · dropout 0.1", "linear 256→K"]
    for i, t in enumerate(layers):
        ax.text(x5 + w5 / 2, yc + 0.04 - i * 0.135, t, ha="center", va="center", fontsize=6.1)
    arrow(ax, x5 + w5 + 0.12, 6.34, yc)

    # (6) output probabilities
    c6, x6 = 6.60, 6.38
    probs = [0.10, 0.06, 0.14, 0.05, 1.0, 0.18, 0.08]
    for i, p in enumerate(probs):
        ax.add_patch(Rectangle((x6, yc + 0.28 - i * 0.085), 0.44 * p, 0.06,
                               fc=TRAIN_EC if i == 4 else "#b5b5b5", ec="none"))
    ax.text(c6, yc + 0.42, "Class\nprobabilities", ha="center", va="bottom", fontsize=7,
            fontweight="bold", linespacing=1.0)
    ax.text(c6, yc - 0.35, "day, degassing\n→ visible with\nactivity", ha="center", va="top", fontsize=6.2,
            linespacing=1.05)

    fig.savefig(OUT.with_suffix(".pdf"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("saved", OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
