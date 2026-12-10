#!/usr/bin/env python3
"""Figure: the four class-grouping schemes (figures/fig_schemes.pdf).

Each column is a scheme and each row one of the nine classes, coloured by operational group; classes merged
by a scheme are drawn as a single block spanning their rows. Run from the repo root:
  python figures/src/fig_schemes.py
"""
import pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = pathlib.Path(__file__).resolve().parent.parent / "fig_schemes"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8,
                     "pdf.fonttype": 42})

CLASSES = ["No visibility", "Cloudy", "Day, no activity", "Night, no activity", "Day, degassing",
           "Day, ash emission", "Night, degassing", "Night, explosion", "Night, incandescence"]
GROUP = ["nv", "nv", "q", "q", "act", "act", "act", "act", "act"]
COL = {"nv": ("#d5e1ec", "#4f7396"), "q": ("#d6ebd0", "#4f8a45"), "act": ("#f8d9c0", "#c0602a")}
GROUP_NAME = {"nv": "Not visible", "q": "Visible without\nactivity", "act": "Visible with\nactivity"}

# scheme: list of blocks (first row, last row, label); unlisted rows stay as single classes
SCHEMES = [
    ("S9", "9 classes", []),
    ("S8-vis", "8 classes", [(0, 1, "Not visible")]),
    ("S8-night", "8 classes", [(7, 8, "Night, explosion\n+ incandescence")]),
    ("S7", "7 classes", [(6, 8, "Night activity")]),
]

ROW_H, GAP, COL_W, COL_GAP = 0.36, 0.06, 1.45, 0.32
GROUP_GAP = 0.16                                      # extra space between operational groups


def row_y(i):
    """Top y of row i (rows go downwards), with extra space between groups."""
    extra = sum(GROUP_GAP for k in range(1, i + 1) if GROUP[k] != GROUP[k - 1])
    return -(i * (ROW_H + GAP) + extra)


def main():
    x_lab = 0.0
    x0 = 1.75                                          # first scheme column
    fig_w = 7.0
    fig, ax = plt.subplots(figsize=(fig_w, 3.55))
    ax.set_xlim(0.36, x0 + 4 * COL_W + 3 * COL_GAP + 0.02)
    ax.set_ylim(row_y(8) - ROW_H - 0.12, 0.62)
    ax.set_axis_off()

    # operational-group brackets and labels on the left
    for g in ("nv", "q", "act"):
        rows = [i for i, gg in enumerate(GROUP) if gg == g]
        top, bot = row_y(rows[0]), row_y(rows[-1]) - ROW_H
        ax.plot([x0 - 0.12] * 2, [top - 0.02, bot + 0.02], color=COL[g][1], lw=2.2, solid_capstyle="butt")
        ax.text(x0 - 0.2, (top + bot) / 2, GROUP_NAME[g], ha="right", va="center", fontsize=8,
                fontweight="bold", color=COL[g][1], linespacing=1.0)

    for s, (name, n_cls, blocks) in enumerate(SCHEMES):
        x = x0 + s * (COL_W + COL_GAP)
        ax.text(x + COL_W / 2, 0.40, name, ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        ax.text(x + COL_W / 2, 0.08, n_cls + (" (reference)" if s == 0 else ""), ha="center", va="bottom",
                fontsize=7.5, color="#444444")
        merged = {i for a, b, _ in blocks for i in range(a, b + 1)}
        items = [(i, i, CLASSES[i]) for i in range(9) if i not in merged] + list(blocks)
        for a, b, label in items:
            top, bot = row_y(a), row_y(b) - ROW_H
            fc, ec = COL[GROUP[a]]
            is_merge = a != b
            ax.add_patch(FancyBboxPatch((x, bot), COL_W, top - bot, boxstyle="round,pad=0,rounding_size=0.06",
                                        fc=fc, ec=ec, lw=1.6 if is_merge else 0.7))
            ax.text(x + COL_W / 2, (top + bot) / 2, label, ha="center", va="center",
                    fontsize=7.3, fontweight="bold" if is_merge else "normal", linespacing=1.0)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT.with_suffix(".png"), dpi=170, bbox_inches="tight", pad_inches=0.02)
    print("saved", OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
