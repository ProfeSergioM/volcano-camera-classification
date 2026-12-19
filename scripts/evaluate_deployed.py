"""Per-view performance of the deployed configuration (Results, "Per-view performance").

DINOv2 ViT-S/14 features, MLP head and the grouping scheme deployed at each view (views.csv),
hour-grouped five-fold cross-validation, synthetic images in training only. Writes the out-of-fold
probabilities of every real frame, which are also the input of scripts/thresholds.py.

Outputs (results/deployed/):
  oof.csv              one row per evaluated real frame: class, prediction and class probabilities
  per_view.csv         macro-F1, activity recall and false alarms per view
  groups_confusion.csv 3x3 confusion matrix of the operational groups, pooled over the network

With --scheme S7 (or any other scheme) the same evaluation is run with that scheme at every view and
written to results/scheme_<name>/, together with the class-level confusion matrix (class_confusion.csv);
the paper uses S7 to show class-level confusions on a set of classes common to all views.

Usage: python scripts/evaluate_deployed.py
       python scripts/evaluate_deployed.py --scheme S7
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from vcc.backbones import DEPLOYED
from vcc.data import deployed_schemes, load_config, load_features, load_metadata
from vcc.evaluate import ACTIVITY, apply_scheme, metrics, oof_view

GROUP = {"no_visibility": "not_visible", "cloudy": "not_visible", "not_visible": "not_visible",
         "day_no_activity": "visible_no_activity", "night_no_activity": "visible_no_activity"}


def group_of(c):
    return GROUP.get(c, "visible_activity")


def one_view(view, image_ids, X, y_raw, groups, synthetic, scheme, ev):
    y = apply_scheme(y_raw, scheme)
    r = oof_view(X, y, groups, synthetic, ev, return_proba=True)
    df = pd.DataFrame(r["proba"], columns=[f"p_{c}" for c in r["classes"]])
    df.insert(0, "pred", r["pred"])
    df.insert(0, "class", r["y"])
    df.insert(0, "scheme", scheme)
    df.insert(0, "view_id", view)
    df.insert(0, "image_id", image_ids[r["mask"]])
    return df


def main(scheme=None):
    cfg = load_config()
    ev = cfg["evaluation"]
    meta = load_metadata(cfg)
    X = load_features(cfg, DEPLOYED)
    schemes = deployed_schemes(cfg)
    df = meta[meta["readable"]]
    jobs = [delayed(one_view)(v, sub["image_id"].values, np.asarray(X[sub.index.values]), sub["class"].values,
                              sub["hour_group"].values, sub["synthetic"].values, scheme or schemes[v], ev)
            for v, sub in df.groupby("view_id")]
    oof = pd.concat(Parallel(n_jobs=ev["n_jobs"])(jobs), ignore_index=True)
    pcols = [c for c in oof.columns if c.startswith("p_")]
    oof[pcols] = oof[pcols].fillna(0.0)
    oof["p_activity"] = oof[[f"p_{c}" for c in ACTIVITY if f"p_{c}" in oof]].sum(axis=1)
    oof["is_activity"] = oof["class"].isin(ACTIVITY)

    out = cfg["results_dir"] / ("deployed" if scheme is None else f"scheme_{scheme}")
    out.mkdir(parents=True, exist_ok=True)
    oof.to_csv(out / "oof.csv", index=False)
    pv = pd.DataFrame([{"view_id": v, "scheme": g["scheme"].iloc[0], **metrics(g["class"].values, g["pred"].values)}
                       for v, g in oof.groupby("view_id")])
    pv.to_csv(out / "per_view.csv", index=False)
    cm = pd.crosstab(oof["class"].map(group_of), oof["pred"].map(group_of))
    cm.to_csv(out / "groups_confusion.csv")
    if scheme is not None:
        pd.crosstab(oof["class"], oof["pred"]).to_csv(out / "class_confusion.csv")

    act, pred_act = oof["is_activity"], oof["pred"].isin(ACTIVITY)
    print(f"mean macro-F1 over {len(pv)} views: {pv['f1_macro'].mean():.3f}")
    print(f"activity recall (pooled): {(act & pred_act).sum()}/{act.sum()} = {(act & pred_act).sum() / act.sum():.3f}")
    print(f"false alarms (pooled):    {(~act & pred_act).sum()}/{(~act).sum()} = "
          f"{(~act & pred_act).sum() / (~act).sum():.3f}")
    print(f"-> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scheme", default=None, help="same scheme at every view (default: deployed scheme per view)")
    main(ap.parse_args().scheme)
