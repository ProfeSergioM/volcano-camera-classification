"""Per-camera versus shared training data (Results, "Per-camera versus shared heads").

Paired comparison on the same hour-grouped folds of each view (scheme S9, synthetic images in
training only):
  per_camera   head trained on the training fold of the view (the deployed configuration)
  joint        same head and fold plus all the images of the other nineteen views
  joint_rest   joint head with the argmax restricted to the classes of the view

Outputs (results/joint_training/): per_view.csv, summary.csv

Usage: python scripts/joint_training.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon

from vcc.backbones import DEPLOYED
from vcc.data import load_config, load_features, load_metadata
from vcc.evaluate import make_folds, metrics, order_classes, view_split
from vcc.heads import HEADS


def one_view(view, X_v, y_v, g_v, syn_v, X_other, y_other, ev):
    import torch
    torch.set_num_threads(1)
    kw = ev.get("head_kwargs", {}).get("mlp", {})
    classes_v, m, extra = view_split(y_v, syn_v, ev["min_per_class"])
    if len(classes_v) < 2:
        return []
    Xs, ys = X_v[m], y_v[m]
    folds = make_folds(ys, g_v[m], ev["n_splits"], ev["seed"])
    pred = {k: np.empty(len(ys), dtype=object) for k in ("per_camera", "joint", "joint_rest")}
    for tr, te in folds:
        X_tr, y_tr = np.concatenate([Xs[tr], X_v[extra]]), np.concatenate([ys[tr], y_v[extra]])
        p = HEADS["mlp"](X_tr, y_tr, Xs[te], classes_v, seed=ev["seed"], **kw)
        pred["per_camera"][te] = np.array(classes_v)[p.argmax(1)]
        X_tr2, y_tr2 = np.concatenate([X_tr, X_other]), np.concatenate([y_tr, y_other])
        classes2 = order_classes(set(y_tr2))
        p2 = HEADS["mlp"](X_tr2, y_tr2, Xs[te], classes2, seed=ev["seed"], **kw)
        pred["joint"][te] = np.array(classes2)[p2.argmax(1)]
        cols = [classes2.index(c) for c in classes_v]
        pred["joint_rest"][te] = np.array(classes_v)[p2[:, cols].argmax(1)]
    return [{"view_id": view, "mode": k, "n_classes": len(classes_v), **metrics(ys, v.astype(str))}
            for k, v in pred.items()]


def main():
    cfg = load_config()
    ev = cfg["evaluation"]
    meta = load_metadata(cfg)
    df = meta[meta["readable"]].reset_index(drop=True)
    X = np.asarray(load_features(cfg, DEPLOYED))[df["image_id"].values]
    y, syn, g = df["class"].values, df["synthetic"].values, df["hour_group"].values
    jobs = []
    for v in sorted(df["view_id"].unique()):
        m = (df["view_id"] == v).values
        jobs.append(delayed(one_view)(v, X[m], y[m], g[m], syn[m], X[~m], y[~m], ev))
    out_df = pd.DataFrame([r for rows in Parallel(n_jobs=ev["n_jobs"])(jobs) for r in rows])
    out = cfg["results_dir"] / "joint_training"
    out.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out / "per_view.csv", index=False)
    summary = out_df.groupby("mode")[["f1_macro", "act_recall", "false_alarm"]].mean()
    summary.to_csv(out / "summary.csv")
    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))
    base = out_df[out_df["mode"] == "per_camera"].set_index("view_id")["f1_macro"]
    for mode in ("joint", "joint_rest"):
        o = out_df[out_df["mode"] == mode].set_index("view_id")["f1_macro"]
        d = o - base
        print(f"{mode} vs per_camera: dF1 {d.mean():+.4f}, higher in {(d > 0).sum()}/{len(d)}, "
              f"Wilcoxon p={wilcoxon(o, base).pvalue:.3f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
