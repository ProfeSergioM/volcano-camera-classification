"""Effect of the synthetic images (Discussion).

Three configurations of the head of each view, deployed grouping scheme, evaluated on the same
hour-grouped folds of real frames (the real frames of the classes with at least ten real images):
  evaluated   classes with >= 10 real images; their synthetic images in training (the protocol of the
              per-view results)
  no_synth    same classes, no synthetic image in training
  deployed    classes with >= 10 images counting real and synthetic ones, all their synthetic images in
              training: the head as deployed, which can also predict activity classes that are
              represented only by synthetic images

Outputs (results/synthetic_ablation/): per_view.csv, summary.csv

Usage: python scripts/synthetic_ablation.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon

from vcc.backbones import DEPLOYED
from vcc.data import deployed_schemes, load_config, load_features, load_metadata
from vcc.evaluate import ACTIVITY, apply_scheme, make_folds, metrics, order_classes, view_split
from vcc.heads import HEADS


def one_view(view, X, y_raw, groups, synthetic, scheme, ev):
    import torch
    torch.set_num_threads(1)
    kw = ev.get("head_kwargs", {}).get("mlp", {})
    y = apply_scheme(y_raw, scheme)
    classes, m, extra = view_split(y, synthetic, ev["min_per_class"])
    if len(classes) < 2:
        return []
    total = pd.Series(y).value_counts()
    classes_dep = order_classes(total[total >= ev["min_per_class"]].index)
    extra_dep = synthetic & np.isin(y, classes_dep)
    synth_only = [c for c in classes_dep if c not in classes]
    Xs, ys = X[m], y[m]
    folds = make_folds(ys, groups[m], ev["n_splits"], ev["seed"])
    configs = {"evaluated": (classes, extra), "no_synth": (classes, np.zeros(len(y), bool)),
               "deployed": (classes_dep, extra_dep)}
    rows = []
    for name, (cls, ext) in configs.items():
        pred = np.empty(len(ys), dtype=object)
        for tr, te in folds:
            P = HEADS["mlp"](np.concatenate([Xs[tr], X[ext]]), np.concatenate([ys[tr], y[ext]]), Xs[te], cls,
                             seed=ev["seed"], **kw)
            pred[te] = np.array(cls)[P.argmax(1)]
        pred = pred.astype(str)
        act, act_p = np.isin(ys, list(ACTIVITY)), np.isin(pred, list(ACTIVITY))
        rows.append({"view_id": view, "config": name, "scheme": scheme, "n_classes": len(cls),
                     "synthetic_only_classes": ",".join(synth_only), "n_synthetic": int(ext.sum()),
                     "n_act": int(act.sum()), "n_act_detected": int((act & act_p).sum()),
                     "n_quiet": int((~act).sum()), "n_false": int((~act & act_p).sum()),
                     **{k: v for k, v in metrics(ys, pred).items() if k in ("f1_macro", "act_recall", "false_alarm")}})
    return rows


def main():
    cfg = load_config()
    ev = cfg["evaluation"]
    meta = load_metadata(cfg)
    X = load_features(cfg, DEPLOYED)
    schemes = deployed_schemes(cfg)
    df = meta[meta["readable"]]
    jobs = [delayed(one_view)(v, np.asarray(X[sub.index.values]), sub["class"].values, sub["hour_group"].values,
                              sub["synthetic"].values, schemes[v], ev) for v, sub in df.groupby("view_id")]
    pv = pd.DataFrame([r for rs in Parallel(n_jobs=ev["n_jobs"])(jobs) for r in rs])
    out = cfg["results_dir"] / "synthetic_ablation"
    out.mkdir(parents=True, exist_ok=True)
    pv.to_csv(out / "per_view.csv", index=False)
    summary = pd.DataFrame([{
        "config": c, "f1_macro_mean": g["f1_macro"].mean(),
        "act_recall_pooled": g["n_act_detected"].sum() / g["n_act"].sum(),
        "false_alarm_pooled": g["n_false"].sum() / g["n_quiet"].sum()} for c, g in pv.groupby("config", sort=False)])
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    w = pv.pivot(index="view_id", columns="config", values="f1_macro")
    for c in ("no_synth", "deployed"):
        d = w[c] - w["evaluated"]
        print(f"{c} - evaluated: mean dF1 {d.mean():+.4f}, higher in {(d > 0.005).sum()}, lower in "
              f"{(d < -0.005).sum()}, Wilcoxon p={wilcoxon(w[c], w['evaluated']).pvalue if (d != 0).any() else float('nan'):.3g}")
    cols = ["f1_macro", "act_recall", "false_alarm"]
    print(pv.pivot(index="view_id", columns="config", values=cols).round(3).to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
