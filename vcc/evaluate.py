"""Class-grouping schemes, cross-validation folds and metrics.

Per-view evaluation protocol (Method, "Evaluation protocol and metrics"):
  - one head per view; classes with fewer than `min_per_class` real images in the view are dropped
  - StratifiedGroupKFold(5) with groups = view + acquisition hour, so that nearly identical frames of
    the same hour never fall in both training and test; the folds depend only on the metadata and
    the seed, so they are shared by all backbones (paired comparison)
  - synthetic images are added to the training data of every fold and never enter the test sets

Operational metrics in addition to macro-F1:
  act_recall   -> share of frames with activity predicted as any activity class
  false_alarm  -> share of frames without activity predicted as an activity class
"""

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

from vcc.heads import HEADS

NIGHT_ACT = {"night_degassing", "night_explosion", "night_incandescence"}
ACTIVITY = {"day_degassing", "day_ash_emission", *NIGHT_ACT,
            "night_activity", "night_explosion_incandescence"}

# Output order of the head. It follows the alphabetical order of the original (Spanish) class codes,
# which fixes the initialization of each output unit and reproduces the results of the paper exactly.
CLASS_ORDER = ["day_ash_emission", "day_degassing", "day_no_activity", "not_visible", "night_activity",
               "night_degassing", "night_explosion", "night_explosion_incandescence",
               "night_incandescence", "night_no_activity", "cloudy", "no_visibility"]

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")


def order_classes(classes) -> list:
    return sorted(classes, key=CLASS_ORDER.index)

SCHEMES = {
    "S9": "nine classes",
    "S8-vis": "cloudy + no visibility -> not visible",
    "S8-night": "night explosion + night incandescence -> night explosion/incandescence",
    "S7": "night degassing + explosion + incandescence -> night activity",
}


def apply_scheme(y: np.ndarray, scheme: str) -> np.ndarray:
    if scheme == "S9":
        return y
    if scheme == "S7":
        return np.where(np.isin(y, list(NIGHT_ACT)), "night_activity", y)
    if scheme == "S8-vis":
        return np.where(np.isin(y, ["cloudy", "no_visibility"]), "not_visible", y)
    if scheme == "S8-night":
        return np.where(np.isin(y, ["night_explosion", "night_incandescence"]),
                        "night_explosion_incandescence", y)
    raise ValueError(f"unknown scheme: {scheme} (available: {list(SCHEMES)})")


def make_folds(y, groups, n_splits, seed, cap_by_groups=False):
    n = min(n_splits, pd.Series(y).value_counts().min())
    if cap_by_groups:
        n = min(n, pd.Series(groups).nunique())
    if n < 2:
        return None
    sgkf = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    # the fold assignment breaks ties by label order, so labels are encoded in CLASS_ORDER
    y_enc = np.array([CLASS_ORDER.index(c) for c in y])
    return list(sgkf.split(np.zeros(len(y)), y_enc, groups))


def metrics(y_true, y_pred) -> dict:
    labels = sorted(set(y_true))
    rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    is_act_t = np.isin(y_true, list(ACTIVITY))
    is_act_p = np.isin(y_pred, list(ACTIVITY))
    return {
        "n": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "act_recall": float(is_act_p[is_act_t].mean()) if is_act_t.any() else np.nan,
        "false_alarm": float(is_act_p[~is_act_t].mean()) if (~is_act_t).any() else np.nan,
        **{f"recall_{c}": v for c, v in zip(labels, rec)},
    }


def view_split(y, synthetic, min_per_class):
    """Classes kept in a view, mask of the real frames that enter the folds and mask of the synthetic
    images that are added to every training fold."""
    counts = pd.Series(y[~synthetic]).value_counts()
    keep = counts[counts >= min_per_class].index
    return order_classes(keep), ~synthetic & np.isin(y, keep), synthetic & np.isin(y, keep)


def oof_view(X, y, groups, synthetic, ev, head="mlp", return_proba=False):
    """Out-of-fold predictions of one view under the hour-grouped protocol."""
    import torch
    torch.set_num_threads(1)
    classes, m, extra = view_split(y, synthetic, ev["min_per_class"])
    if len(classes) < 2:
        return None
    folds = make_folds(y[m], groups[m], ev["n_splits"], ev["seed"])
    if folds is None:
        return None
    Xs, ys = X[m], y[m]
    P = np.zeros((len(ys), len(classes)), dtype=np.float32)
    for tr, te in folds:
        P[te] = HEADS[head](np.concatenate([Xs[tr], X[extra]]), np.concatenate([ys[tr], y[extra]]),
                            Xs[te], classes, seed=ev["seed"], **ev.get("head_kwargs", {}).get(head, {}))
    out = {"mask": m, "classes": classes, "y": ys, "pred": np.array(classes)[P.argmax(1)],
           "n_folds": len(folds)}
    if return_proba:
        out["proba"] = P
    return out


def _bench_view(view, X, y_raw, groups, synthetic, heads, schemes, ev):
    rows = []
    for scheme in schemes:
        y = apply_scheme(y_raw, scheme)
        for head in heads:
            r = oof_view(X, y, groups, synthetic, ev, head)
            if r is None:
                continue
            rows.append({"view_id": view, "scheme": scheme, "head": head, "n_classes": len(r["classes"]),
                         "n_folds": r["n_folds"], **metrics(r["y"], r["pred"])})
    return rows


def eval_per_view(meta: pd.DataFrame, X: np.ndarray, ev: dict, heads, schemes) -> pd.DataFrame:
    """Hour-grouped cross-validation of every view, scheme and head (readable images only)."""
    df = meta[meta["readable"]]
    Xr = X[df.index.values]
    jobs = []
    for view, sub in df.groupby("view_id"):
        pos = df.index.get_indexer(sub.index)
        jobs.append(delayed(_bench_view)(view, Xr[pos], sub["class"].values, sub["hour_group"].values,
                                         sub["synthetic"].values, heads, schemes, ev))
    res = Parallel(n_jobs=ev.get("n_jobs", -1))(jobs)
    return pd.DataFrame([r for rows in res for r in rows])
