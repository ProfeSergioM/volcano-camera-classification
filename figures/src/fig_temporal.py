#!/usr/bin/env python3
"""Figure: generalization to days not seen in training (figures/fig_temporal.pdf).

Per view, deployed configuration (DINOv2 ViT-S/14 features, MLP head, deployed grouping scheme):
(a) macro-F1 and (b) false-alarm rate under the hour-grouped partition (reference, as in Table 4), the
day-grouped partition and the chronological partition, the last two restricted to test frames whose class is
represented in the training data of the fold. Views are numbered as in Table 1.
Data: figures/src/data/temporal_per_view.csv (from scripts/temporal_validation.py,
results/temporal/dinov2_vits14_reg_deployed/per_view.csv). Run from the repo root:
  python figures/src/fig_temporal.py
"""
import csv
import pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "fig_temporal"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7.5,
                     "axes.linewidth": 0.8, "pdf.fonttype": 42})
PROT = [("hora", "Hour-grouped (reference)", "o", "black", "black"),
        ("dia_vistas", "Day-grouped", "o", "#0072b2", "#0072b2"),
        ("futuro_vistas", "Chronological", "D", "#d55e00", "white")]


def val(r, k):
    return float(r[k]) if r[k] != "" else np.nan


def main():
    rows = list(csv.DictReader(open(HERE / "data" / "temporal_per_view.csv", encoding="utf-8")))
    n = len(rows)
    x = np.arange(n)
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.0, 3.9), sharex=True, gridspec_kw={"hspace": 0.12})
    for ax, metric, k in ((a, "f1_macro", 1), (b, "false_alarm", 100)):
        ref = np.array([val(r, f"{metric}_hora") for r in rows]) * k
        day = np.array([val(r, f"{metric}_dia_vistas") for r in rows]) * k
        for j in range(n):
            ax.plot([x[j], x[j]], [ref[j], day[j]], color="#9ecae1", lw=1.6, zorder=1)
        for key, _, mk, ec, fc in PROT:
            v = np.array([val(r, f"{metric}_{key}") for r in rows]) * k
            off = 0.22 if key == "futuro_vistas" else 0
            ax.plot(x + off, v, mk, ms=4.2 if mk == "o" else 3.6, mec=ec, mfc=fc, mew=1.0, ls="none", zorder=3)
        ax.grid(axis="y", lw=0.3, color="#dddddd")
        vol = [r["volcano"] for r in rows]
        for j in range(1, n):
            if vol[j] != vol[j - 1]:
                ax.axvline(j - 0.5, color="#999999", lw=0.6)
    a.set_ylabel("Macro-F1"); a.set_ylim(0, 1.04)
    b.set_ylabel("False alarms (%)"); b.set_ylim(-2, 58)
    for ax, tag in ((a, "(a)"), (b, "(b)")):
        ax.text(-0.075, 1.0, tag, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
    vol = [r["volcano"] for r in rows]
    starts = [0] + [j for j in range(1, n) if vol[j] != vol[j - 1]] + [n]
    for s0, s1 in zip(starts[:-1], starts[1:]):
        a.text((s0 + s1 - 1) / 2, 1.02, vol[s0].replace("Puyehue-Cordón Caulle", "Puyehue-C. Caulle"),
               ha="center", va="bottom", fontsize=6.5, style="italic", transform=a.get_xaxis_transform())
    b.set_xticks(x); b.set_xticklabels([f"{r['no']} {r['view']}" for r in rows], rotation=55, ha="right",
                                       rotation_mode="anchor", fontsize=6.3)
    b.set_xlim(-0.6, n - 0.4)
    b.legend(handles=[Line2D([], [], ls="none", marker=mk, mec=ec, mfc=fc, ms=4.2, label=lab)
                      for _, lab, mk, ec, fc in PROT],
             loc="upper right", fontsize=6.3, frameon=True, fancybox=False, edgecolor="#999999")
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("saved", OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
