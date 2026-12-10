#!/usr/bin/env python3
"""Figure: per-view gain of the grouping schemes over S9 (figures/fig_schemes_per_view.pdf).

Each cell is the change in cross-validated macro-F1 of a grouped scheme relative to the nine-class scheme S9 for
one view (DINOv2 ViT-S/14 features, MLP head); the outlined cell is the scheme selected for the view (gain of at
least one point, otherwise S9). The top row gives the S9 macro-F1 of the view.
Data: figures/src/data/schemes_per_view.csv (from scripts/benchmark.py,
results/benchmark/per_view.csv, five-fold CV grouped by view and hour, real test images). Run from the repo root:
  python figures/src/fig_schemes_per_view.py
"""
import csv
import pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "fig_schemes_per_view"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7.5,
                     "axes.linewidth": 0.8, "pdf.fonttype": 42})
SCHEMES = ["S8-vis", "S8-night", "S7"]


def main():
    rows = list(csv.DictReader(open(HERE / "data" / "schemes_per_view.csv", encoding="utf-8")))
    n = len(rows)
    s9 = np.array([float(r["f1_S9"]) for r in rows])
    d = np.array([[100 * (float(r[f"f1_{s}"]) - float(r["f1_S9"])) for r in rows] for s in SCHEMES])

    fig, ax = plt.subplots(figsize=(7.0, 2.45))
    norm = TwoSlopeNorm(vmin=-12, vcenter=0, vmax=12)
    im = ax.imshow(d, cmap="RdBu", norm=norm, aspect="auto", extent=(-0.5, n - 0.5, 3.5, 0.5))
    # S9 reference row
    ax.add_patch(Rectangle((-0.5, -0.5), n, 1, fc="#f2f2f2", ec="none"))
    for j in range(n):
        ax.text(j, 0, f"{s9[j]:.3f}", ha="center", va="center", fontsize=5.6)
        for i in range(3):
            v = d[i, j]
            ax.text(j, i + 1, f"{v:+.1f}" if abs(v) >= 0.05 else "0", ha="center", va="center", fontsize=5.6,
                    color="white" if abs(v) > 7 else "black")
        ch = rows[j]["chosen"]
        i = 0 if ch == "S9" else SCHEMES.index(ch) + 1
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc="none", ec="black", lw=1.4, zorder=4))
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(3.5, -0.5)
    ax.set_yticks(range(4)); ax.set_yticklabels(["S9 (macro-F1)", "S8-vis", "S8-night", "S7"])
    ax.set_xticks(range(n)); ax.set_xticklabels([f"{r['no']} {r['view']}" for r in rows], rotation=55,
                                                 ha="right", rotation_mode="anchor", fontsize=6.3)
    ax.tick_params(length=0)
    # volcano separators and names
    vol = [r["volcano"] for r in rows]
    starts = [0] + [j for j in range(1, n) if vol[j] != vol[j - 1]] + [n]
    for a, b in zip(starts[:-1], starts[1:]):
        if a > 0:
            ax.axvline(a - 0.5, color="black", lw=0.8)
        ax.text((a + b - 1) / 2, -0.85, vol[a].replace("Puyehue-Cordón Caulle", "Puyehue-C. Caulle"),
                ha="center", va="bottom", fontsize=6.5, style="italic")
    ax.axhline(0.5, color="black", lw=0.8)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Change in macro-F1 vs S9\n(percentage points)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("saved", OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
