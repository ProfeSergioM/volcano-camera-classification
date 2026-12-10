"""Backbone benchmark and class-grouping schemes (Results, "Backbone selection" and
"Class-grouping schemes").

For every backbone, grouping scheme and head (MLP and logistic-regression probe), hour-grouped
five-fold cross-validation of every view on the precomputed features. The folds depend only on the
metadata and the seed, so all backbones are compared on the same partitions. Per-backbone means are
compared with the previous extractor (ConvNeXt-T IN-1k) by a paired Wilcoxon test over views.

Outputs (results/benchmark/): per_view.csv, summary.csv

Usage: python scripts/benchmark.py                        # 8 backbones x 4 schemes x 2 heads
       python scripts/benchmark.py --backbones dinov2_vits14_reg --schemes S9 --heads mlp
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from vcc.backbones import BACKBONES, BASELINE
from vcc.data import load_config, load_features, load_metadata
from vcc.evaluate import SCHEMES, eval_per_view

METRICS = ["f1_macro", "balanced_accuracy", "act_recall", "false_alarm"]


def summarize(pv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scheme, head), g in pv.groupby(["scheme", "head"]):
        base = g[g["backbone"] == BASELINE].set_index("view_id")["f1_macro"]
        for bb, gb in g.groupby("backbone"):
            r = {"scheme": scheme, "head": head, "backbone": bb, "n_views": gb["view_id"].nunique(),
                 **{m: gb[m].mean() for m in METRICS}}
            if bb != BASELINE and not base.empty:
                f1 = gb.set_index("view_id")["f1_macro"]
                d = (f1 - base).dropna()
                r.update({"delta_f1_vs_baseline": d.mean(), "views_higher": int((d > 0).sum()),
                          "wilcoxon_p": wilcoxon(d).pvalue if np.any(d != 0) else np.nan})
            rows.append(r)
    return pd.DataFrame(rows).sort_values(["scheme", "head", "f1_macro"], ascending=[True, True, False])


def main(backbones, schemes, heads):
    cfg = load_config()
    meta = load_metadata(cfg)
    out = cfg["results_dir"] / "benchmark"
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for bb in backbones:
        print(f"[{bb}]")
        X = np.asarray(load_features(cfg, bb))
        frames.append(eval_per_view(meta, X, cfg["evaluation"], heads, schemes).assign(backbone=bb))
    pv = pd.concat(frames, ignore_index=True)
    pv.to_csv(out / "per_view.csv", index=False)
    summary = summarize(pv)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"-> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbones", default=",".join(BACKBONES))
    ap.add_argument("--schemes", default=",".join(SCHEMES))
    ap.add_argument("--heads", default="mlp,logreg")
    a = ap.parse_args()
    main(a.backbones.split(","), a.schemes.split(","), a.heads.split(","))
