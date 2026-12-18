"""Generalization to days withheld from training (Results, "Generalization to unseen days", and the "New days" column of the backbone table).

The deployed configuration is evaluated under three partitions of the dated real frames of each view:
  hour     five-fold StratifiedGroupKFold with groups = acquisition hour (reference)
  day      five-fold StratifiedGroupKFold with groups = calendar day (UTC)
  chrono   training on the earliest days and testing on the most recent ones; days are added to the
           test set from the most recent one backwards until it holds at least 20% of the real frames
Because the images of a class are often concentrated in few days, `day` and `chrono` are also
reported restricted to the test frames whose class has at least MIN_SEEN training images (real or
synthetic) in the fold (`day_seen`, `chrono_seen`).

Usage: python scripts/temporal_validation.py                                 # deployed configuration
       python scripts/temporal_validation.py --backbone convnext_tiny_in1k --scheme S9   # backbone table
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon

from vcc.backbones import BACKBONES, DEPLOYED
from vcc.data import deployed_schemes, load_config, load_features, load_metadata
from vcc.evaluate import ACTIVITY, apply_scheme, make_folds, metrics, view_split
from vcc.heads import HEADS

PROTOCOLS = ("hour", "day", "chrono")
TEST_FRAC = 0.2
MIN_SEEN = 10


def folds_for(protocol, y, hours, days, ev):
    if protocol == "chrono":
        order = pd.Series(days).value_counts().sort_index()
        cum = order[::-1].cumsum()
        test_days = set(cum[cum.shift(fill_value=0) < TEST_FRAC * len(y)].index)
        if len(test_days) == len(order):          # a single day: no past to train on
            return None
        te = np.isin(days, list(test_days))
        return [(np.where(~te)[0], np.where(te)[0])]
    return make_folds(y, hours if protocol == "hour" else days, ev["n_splits"], ev["seed"],
                      cap_by_groups=True)


def eval_view(view, X, y_raw, hours, days, synthetic, scheme, ev, head="mlp"):
    import torch
    torch.set_num_threads(1)
    y = apply_scheme(y_raw, scheme)
    classes, m, extra = view_split(y, synthetic, ev["min_per_class"])
    if len(classes) < 2:
        return []
    Xs, ys, hs, ds = X[m], y[m], hours[m], days[m]
    rows = []
    for protocol in PROTOCOLS:
        folds = folds_for(protocol, ys, hs, ds, ev)
        if folds is None:
            continue
        pred = np.full(len(ys), None, dtype=object)
        seen = np.zeros(len(ys), bool)
        for tr, te in folds:
            y_tr = np.concatenate([ys[tr], y[extra]])
            P = HEADS[head](np.concatenate([Xs[tr], X[extra]]), y_tr, Xs[te], classes, seed=ev["seed"],
                             **ev.get("head_kwargs", {}).get(head, {}))
            pred[te] = np.array(classes)[P.argmax(1)]
            seen[te] = pd.Series(y_tr).value_counts().reindex(ys[te]).fillna(0).values >= MIN_SEEN
        tested = pred != None  # noqa: E711  (chrono only tests the most recent days)
        variants = [(protocol, tested)] + ([(f"{protocol}_seen", tested & seen)] if protocol != "hour" else [])
        for name, mask in variants:
            if mask.sum() == 0 or len(set(ys[mask])) < 2:
                continue
            yt, yp = ys[mask], pred[mask].astype(str)
            act, act_p = np.isin(yt, list(ACTIVITY)), np.isin(yp, list(ACTIVITY))
            rows.append({"view_id": view, "protocol": name, "scheme": scheme, "n_folds": len(folds),
                         "n_days": int(pd.Series(ds).nunique()), "n_test": int(mask.sum()),
                         "share_test": float(mask.sum() / tested.sum()),
                         "n_act": int(act.sum()), "n_act_detected": int((act & act_p).sum()),
                         "n_quiet": int((~act).sum()), "n_false": int((~act & act_p).sum()),
                         **{k: v for k, v in metrics(yt, yp).items()
                            if k in ("f1_macro", "balanced_accuracy", "act_recall", "false_alarm")}})
    return rows


def main(backbone, scheme, head="mlp"):
    cfg = load_config()
    ev = cfg["evaluation"]
    meta = load_metadata(cfg)
    X = load_features(cfg, backbone)
    schemes = deployed_schemes(cfg)
    # real frames without a timestamp cannot be placed in time; synthetic images do not need one
    df = meta[meta["readable"] & (meta["synthetic"] | meta["timestamp_utc"].notna())]
    days = df["day_group"].fillna("synthetic").values
    jobs = []
    for view, sub in df.groupby("view_id"):
        pos = df.index.get_indexer(sub.index)
        jobs.append(delayed(eval_view)(view, np.asarray(X[sub.index.values]), sub["class"].values,
                                       sub["hour_group"].values, days[pos], sub["synthetic"].values,
                                       schemes[view] if scheme == "deployed" else scheme, ev, head))
    pv = pd.DataFrame([r for rs in Parallel(n_jobs=ev["n_jobs"])(jobs) for r in rs])
    out = cfg["results_dir"] / "temporal" / (f"{backbone}_{scheme}" + ("" if head == "mlp" else f"_{head}"))
    out.mkdir(parents=True, exist_ok=True)
    pv.to_csv(out / "per_view.csv", index=False)

    summary = pd.DataFrame([{
        "protocol": p, "n_views": len(g), "f1_macro_mean": g["f1_macro"].mean(),
        "share_test_mean": g["share_test"].mean(),
        "act_recall_pooled": g["n_act_detected"].sum() / g["n_act"].sum(),
        "false_alarm_pooled": g["n_false"].sum() / g["n_quiet"].sum()} for p, g in pv.groupby("protocol", sort=False)])
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    w = pv.pivot(index="view_id", columns="protocol", values="f1_macro")
    for p in ("day", "day_seen", "chrono", "chrono_seen"):
        if p in w:
            d = w[[p, "hour"]].dropna()
            print(f"{p} vs hour: {len(d)} views, mean dF1 {(d[p] - d['hour']).mean():+.3f}, "
                  f"Wilcoxon p={wilcoxon(d[p], d['hour']).pvalue:.3g}")
    print(f"-> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", default=DEPLOYED, choices=list(BACKBONES))
    ap.add_argument("--scheme", default="deployed", help="deployed (per view, views.csv) or S9, S8-vis, ...")
    ap.add_argument("--head", default="mlp", choices=list(HEADS), help="mlp (default) or logreg (linear probe)")
    a = ap.parse_args()
    main(a.backbone, a.scheme, a.head)
