#!/usr/bin/env python3
"""Figure: backbone benchmark (figures/fig_backbones.pdf).

(a) Mean macro-F1 over the 20 views (scheme S9) against CPU latency per image (batch of one); marker shape
    gives the licence. (b) Mean macro-F1 of each backbone under the four grouping schemes.
Data: figures/src/data/backbones.csv (from scripts/benchmark.py, results/benchmark/summary.csv,
frozen features + MLP head, five-fold CV grouped by view and hour, real test images). Run from the repo root:
  python figures/src/fig_backbones.py
"""
import csv
import pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "fig_backbones"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7.5,
                     "axes.linewidth": 0.8, "pdf.fonttype": 42})
CHOSEN = "dinov2_s14_reg"
FAMILY_COL = {"DINOv2": "#0072b2", "DINOv3": "#009e73", "SigLIP": "#cc79a7", "ConvNeXt": "#d55e00"}
LABEL_OFF = {"dinov2_s14_reg": (7, -3), "dinov3_s16": (4, 7), "dinov3_b16": (5, -8), "siglip2_b16": (0, 8),
             "dinov2_b14_reg": (6, -3), "convnext_t_in1k": (6, -7), "convnext_t_in22k": (6, 5),
             "dinov3_convnext_t": (6, -3)}


def family(name):
    return next(k for k in FAMILY_COL if name.startswith(k) or (k == "ConvNeXt" and name.startswith("ConvNeXt")))


def main():
    rows = list(csv.DictReader(open(HERE / "data" / "backbones.csv")))
    for r in rows:
        r["fam"] = "DINOv3" if r["name"].startswith("DINOv3") else family(r["name"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1.15, 1]})

    # (a) performance vs latency
    for r in rows:
        restricted = r["license"] == "dinov3-license"
        a.plot(float(r["latency_ms"]), float(r["f1_s9"]), "s" if restricted else "o", ms=7 if r["backbone"] == CHOSEN else 5.5,
               mfc=FAMILY_COL[r["fam"]] if not restricted else "white", mec=FAMILY_COL[r["fam"]], mew=1.4,
               zorder=3)
        dx, dy = LABEL_OFF[r["backbone"]]
        a.annotate(r["name"], (float(r["latency_ms"]), float(r["f1_s9"])), xytext=(dx, dy),
                   textcoords="offset points", ha="left" if dx > 0 else "right" if dx < 0 else "center", va="center", fontsize=6.5,
                   fontweight="bold" if r["backbone"] == CHOSEN else "normal")
    a.set_xlabel("CPU latency per image (ms)")
    a.set_ylabel("Mean macro-F1 (S9)")
    a.set_xlim(15, 62); a.set_ylim(0.888, 0.917)
    a.grid(lw=0.3, color="#cccccc")
    a.legend(handles=[Line2D([], [], ls="none", marker="o", mfc="#777777", mec="#777777", label="Apache 2.0 / BSD"),
                      Line2D([], [], ls="none", marker="s", mfc="white", mec="#777777", mew=1.4,
                             label="DINOv3 licence")],
             loc="lower right", fontsize=6.5, frameon=True, fancybox=False, edgecolor="#999999")
    a.set_title("(a)", loc="left", fontsize=8, fontweight="bold")

    # (b) macro-F1 per grouping scheme
    schemes = [("f1_s9", "S9"), ("f1_s8vis", "S8-vis"), ("f1_s8night", "S8-night"), ("f1_s7", "S7")]
    order = sorted(rows, key=lambda r: -float(r["f1_s9"]))
    for r in order:
        ys = [float(r[k]) for k, _ in schemes]
        chosen = r["backbone"] == CHOSEN
        b.plot(range(4), ys, marker="o", color=FAMILY_COL[r["fam"]], lw=2.0 if chosen else 0.8, ms=4 if chosen else 2.5,
               alpha=1 if chosen else 0.75, zorder=3 if chosen else 2,
               ls="-" if r["license"] != "dinov3-license" else (0, (3, 2)))
    b.set_xticks(range(4)); b.set_xticklabels([s for _, s in schemes])
    b.set_ylabel("Mean macro-F1"); b.set_ylim(0.876, 0.962)
    b.grid(lw=0.3, color="#cccccc")
    b.legend(handles=[Line2D([], [], color=c, lw=1.2, label=f) for f, c in FAMILY_COL.items()]
             + [Line2D([], [], color="#777777", lw=1.2, label="Apache 2.0 / BSD"),
                Line2D([], [], color="#777777", lw=1.2, ls=(0, (3, 2)), label="DINOv3 licence")],
             loc="upper left", fontsize=6.5, frameon=True, fancybox=False, edgecolor="#999999", ncol=2)
    b.set_title("(b)", loc="left", fontsize=8, fontweight="bold")

    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("saved", OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
