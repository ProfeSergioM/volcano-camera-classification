#!/usr/bin/env python3
"""Figure: operating point of the activity alert (figures/fig_thresholds.pdf).

Out-of-fold probabilities of the deployed configuration (hour-grouped cross-validation, real frames of
the twenty views). P(activity) is the sum of the probabilities of the activity classes.
(a) Missed activity against false alarms, pooled over the network, for a single threshold on
    P(activity) and for per-view thresholds chosen with a common cost; the circle is the argmax rule.
(b) Missed activity and false alarms as a function of the single threshold.
Data: figures/src/data/threshold_curve.csv and threshold_per_view.csv (scripts/thresholds.py of the code
repository). Run from the repo root:  python figures/src/fig_thresholds.py
"""
import csv
import pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "fig_thresholds"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7.5,
                     "axes.linewidth": 0.8, "pdf.fonttype": 42})
BLUE, ORANGE, GREY = "#0072b2", "#d55e00", "#666666"
ARGMAX = (2.11, 3.53)          # false alarms, missed (%), argmax rule (Table 4)


def read(name):
    rows = list(csv.DictReader(open(HERE / "data" / name, encoding="utf-8")))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def main():
    c = read("threshold_curve.csv")
    v = read("threshold_per_view.csv")
    keep = c["threshold"] < 1.0
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"wspace": 0.32})

    a.plot(100 * c["false_alarm"][keep], 100 * c["missed"][keep], color=BLUE, lw=1.6, label="single threshold")
    o = np.argsort(v["false_alarm"])
    a.plot(100 * v["false_alarm"][o], 100 * v["missed"][o], color=ORANGE, lw=1.4, ls="--",
           label="per-view thresholds")
    a.plot(*ARGMAX, "o", ms=6, mfc="white", mec="black", mew=1.2, zorder=4, label="argmax (deployed)")
    for t, dx, dy in ((0.10, 3, 5), (0.05, 5, 3)):
        i = int(np.argmin(np.abs(c["threshold"] - t)))
        x, y = 100 * c["false_alarm"][i], 100 * c["missed"][i]
        a.plot(x, y, "s", ms=4, color=BLUE, zorder=4)
        a.annotate(f"{t:.2f}", (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=6.8, color=BLUE)
    a.set_xlim(0, 6); a.set_ylim(0, 8)
    a.set_xlabel("False alarms (%)")
    a.set_ylabel("Missed activity (%)")
    a.grid(lw=0.3, color="#dddddd")
    a.legend(loc="upper right", fontsize=6.5, frameon=True, fancybox=False, edgecolor="#999999")

    t = c["threshold"][keep & (c["threshold"] > 0)]
    m = keep & (c["threshold"] > 0)
    b.plot(t, 100 * c["missed"][m], color=BLUE, lw=1.6, label="missed activity")
    b.plot(t, 100 * c["false_alarm"][m], color=GREY, lw=1.6, label="false alarms")
    for x in (0.05, 0.10):
        b.axvline(x, color="#999999", lw=0.7, ls=":")
    b.set_xscale("log"); b.set_xlim(0.005, 1)
    b.set_ylim(0, 8)
    b.set_xlabel("Threshold on P(activity)")
    b.set_ylabel("%")
    b.grid(lw=0.3, color="#dddddd")
    b.legend(loc="upper center", fontsize=6.5, frameon=True, fancybox=False, edgecolor="#999999")
    for ax, tag in ((a, "(a)"), (b, "(b)")):
        ax.text(-0.13, 1.02, tag, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("saved", OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
