"""A new camera: how many of its own labels are needed? (Results, "Per-camera versus shared heads").

Each view in turn is withheld: a head is trained on the other nineteen views plus a growing sample of
labelled frames of the withheld view (0, 25, 50, 100, 200, 400 per class at most) and evaluated on
its remaining real frames. Labelled frames are drawn as whole acquisition hours, because a camera
takes several nearly identical frames within an hour and labelling proceeds by batches.
Scheme S9, synthetic images of the other views in training.

Output: results/new_camera/curve.csv

Usage: python scripts/new_camera.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from vcc.backbones import DEPLOYED
from vcc.data import load_config, load_features, load_metadata
from vcc.evaluate import metrics, order_classes
from vcc.heads import HEADS

N_OWN = [0, 25, 50, 100, 200, 400]     # cap on own labelled frames PER CLASS


def sample_hours(rng, y, groups, n_per_class):
    """Indices of the frames labelled at the new view: whole hours, from the rarest class to the
    most common one, until each class reaches its quota."""
    chosen, covered = set(), np.zeros(len(y), bool)
    for c in pd.Series(y).value_counts(ascending=True).index:
        is_c = y == c
        while covered[is_c].sum() < n_per_class:
            cand = [g for g in np.unique(groups[is_c]) if g not in chosen]
            if not cand:
                break
            g = cand[rng.integers(len(cand))]
            chosen.add(g)
            covered |= groups == g
    return np.flatnonzero(covered)


def one_view(view, X_out, y_out, g_out, X_in, y_in, ev):
    import torch
    torch.set_num_threads(1)
    rng = np.random.default_rng(ev["seed"])
    rows = []
    for n in N_OWN:
        tr_idx = sample_hours(rng, y_out, g_out, n) if n else np.array([], dtype=int)
        te_idx = np.setdiff1d(np.arange(len(y_out)), tr_idx)
        y_tr = np.concatenate([y_in, y_out[tr_idx]])
        classes = order_classes(set(y_tr))       # only classes seen in training can be predicted
        seen = np.isin(y_out[te_idx], classes)
        if seen.sum() < 10:
            continue
        P = HEADS["mlp"](np.concatenate([X_in, X_out[tr_idx]]), y_tr, X_out[te_idx][seen], classes,
                         seed=ev["seed"], **ev.get("head_kwargs", {}).get("mlp", {}))
        rows.append({"view_id": view, "n_own_per_class": n, "n_train_own": len(tr_idx),
                     "n_hours_labelled": int(len(np.unique(g_out[tr_idx]))) if len(tr_idx) else 0,
                     **metrics(y_out[te_idx][seen], np.array(classes)[P.argmax(1)])})
    return rows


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
        ev_mask = m & ~syn                        # evaluated on real frames only
        jobs.append(delayed(one_view)(v, X[ev_mask], y[ev_mask], g[ev_mask], X[~m], y[~m], ev))
    res = pd.DataFrame([r for rows in Parallel(n_jobs=ev["n_jobs"])(jobs) for r in rows])
    out = cfg["results_dir"] / "new_camera"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "curve.csv", index=False)
    print(res.groupby("n_own_per_class")[["f1_macro", "act_recall", "false_alarm"]].mean()
          .to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
