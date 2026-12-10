#!/usr/bin/env python3
"""Figure: performance of the deployed configuration (figures/fig_pervista.pdf).

(a) Confusion matrix between the three operational groups, pooled over the real frames of the twenty views
    (out-of-fold predictions, deployed grouping scheme of each view). Cells show the row percentage and count.
(b) Activity recall against false-alarm rate for the fourteen views whose evaluation includes activity
    classes, numbered as in Table 1 and coloured by volcano.
Data: figures/src/data/groups_confusion.csv and figures/src/data/schemes_per_view.csv (from
scripts/evaluate_deployed.py: DINOv2 ViT-S/14 features, MLP head, five-fold CV grouped by view and hour). Run from the repo root:
  python figures/src/fig_pervista.py
"""
import csv
import pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "fig_pervista"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7.5,
                     "axes.linewidth": 0.8, "pdf.fonttype": 42})
GROUPS = ["not_visible", "visible_quiet", "visible_active"]
GLABEL = ["Not\nvisible", "Visible,\nno activity", "Visible,\nactivity"]
VCOL = {"Nevados de Chillán": "#d55e00", "Llaima": "#e69f00", "Villarrica": "#cc79a7",
        "Puyehue-Cordón Caulle": "#009e73", "Calbuco": "#0072b2"}
LABEL_OFF = {8: (10, 9), 12: (8, -42), 17: (8, -53), 5: (4, 3), 7: (-4, 0), 14: (4, -1), 1: (4, 3),
             10: (4, -3)}  # view number -> (dx, dy) in points, for crowded labels
LEADER = {8, 12, 17}


def main():
    cm = np.zeros((3, 3), int)
    for r in csv.DictReader(open(HERE / "data" / "groups_confusion.csv")):
        cm[GROUPS.index(r["true"]), GROUPS.index(r["pred"])] = int(r["n"])
    views = [r for r in csv.DictReader(open(HERE / "data" / "schemes_per_view.csv", encoding="utf-8"))
             if r["act_recall"] != ""]

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1, 1.25]})
    p = cm / cm.sum(1, keepdims=True)
    a.imshow(p, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            a.text(j, i, f"{100 * p[i, j]:.1f}%\n({cm[i, j]:,})", ha="center", va="center", fontsize=6.8,
                   color="white" if p[i, j] > 0.5 else "black", linespacing=1.1)
    a.set_xticks(range(3)); a.set_xticklabels(GLABEL, fontsize=6.5)
    a.set_yticks(range(3)); a.set_yticklabels(GLABEL, fontsize=6.5)
    a.set_xlabel("Predicted group"); a.set_ylabel("True group")
    a.set_title("(a)", loc="left", fontsize=8, fontweight="bold")

    for r in views:
        x, y = 100 * float(r["false_alarm"]), float(r["act_recall"])
        b.plot(x, y, "o", ms=5.5, mfc=VCOL[r["volcano"]], mec="white", mew=0.6, zorder=3)
        dx, dy = LABEL_OFF.get(int(r["no"]), (4, 0))
        b.annotate(f"{r['no']} {r['view']}", (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6,
                   va="center", ha="left" if dx >= 0 else "right",
                   arrowprops=dict(arrowstyle="-", lw=0.4, color="#777777", shrinkA=0, shrinkB=2.5)
                   if int(r["no"]) in LEADER else None)
    b.set_xlabel("False alarms (%)"); b.set_ylabel("Activity recall")
    b.set_xlim(-0.5, 13.5); b.set_ylim(0.845, 1.012)
    b.grid(lw=0.3, color="#dddddd")
    b.legend(handles=[plt.Line2D([], [], ls="none", marker="o", mfc=c, mec="white", ms=5.5, label=v)
                      for v, c in VCOL.items() if v not in ("Calbuco",)],
             loc="lower right", fontsize=6.3, frameon=True, fancybox=False, edgecolor="#999999")
    b.set_title("(b)", loc="left", fontsize=8, fontweight="bold")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("saved", OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
