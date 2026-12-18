"""Number of labelled days versus number of labelled images (Discussion, "What the per-camera classifiers learn").

Tests whether generalization to new days is limited by the number of distinct days that the labels
of a class come from, at a fixed number of labelled images. Under the day-grouped partition of the
deployed configuration, the real training frames of each class in each fold are subsampled to the
same budget of N images, drawn from at most K days:
  the days of the class are visited in random order, and images are taken in turn from the first K
  days (one per day per round) until N images are reached; when those K days hold fewer than N
  images, further days are added in the same random order.
So the conditions differ only in how many days the N images come from. Classes with fewer than N
training images keep all of them in every condition, and the synthetic images are added unchanged.
Evaluation uses the test frames of each fold whose class has at least MIN_SEEN training images
(real or synthetic), as in `day_seen` of scripts/temporal_validation.py.

Usage: python scripts/day_diversity.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from vcc.backbones import DEPLOYED
from vcc.data import deployed_schemes, load_config, load_features, load_metadata
from vcc.evaluate import ACTIVITY, apply_scheme, make_folds, metrics, view_split
from vcc.heads import HEADS

BUDGETS = (25, 50, 100)
MAX_DAYS = (1, 2, 4, 8, 1000)       # 1000 = no limit: images spread over every training day
SEEDS = (0, 1, 2)
MIN_SEEN = 10


def subsample(idx_by_day, n, k, rng):
    """Indices of n images of one class taken in turn from the first k days of a random day order."""
    days = list(idx_by_day)
    rng.shuffle(days)
    pools = [list(rng.permutation(idx_by_day[d])) for d in days]
    chosen, used = [], min(k, len(pools))
    while len(chosen) < n:
        took = False
        for p in pools[:used]:
            if p and len(chosen) < n:
                chosen.append(p.pop()); took = True
        if not took:
            if used == len(pools):
                break
            used += 1
    return np.array(chosen, dtype=int), len({d for d, p in zip(days, pools) if len(p) < len(idx_by_day[d])})


def eval_view(view, X, y_raw, days, synthetic, scheme, ev):
    import torch
    torch.set_num_threads(1)
    y = apply_scheme(y_raw, scheme)
    classes, m, extra = view_split(y, synthetic, ev["min_per_class"])
    if len(classes) < 2:
        return []
    Xs, ys, ds = X[m], y[m], days[m]
    folds = make_folds(ys, ds, ev["n_splits"], ev["seed"], cap_by_groups=True)
    if folds is None:
        return []
    rows = []
    for fi, (tr, te) in enumerate(folds):
        for n in BUDGETS:
            for k in MAX_DAYS:
                for seed in SEEDS:
                    rng = np.random.default_rng(1000 * seed + fi)
                    sel, ndays = [], []
                    for c in classes:
                        ic = tr[ys[tr] == c]
                        if len(ic) == 0:
                            continue
                        by_day = {d: ic[ds[ic] == d] for d in np.unique(ds[ic])}
                        s, nd = subsample(by_day, n, k, rng)
                        sel.append(s); ndays.append(nd)
                    sel = np.concatenate(sel)
                    y_tr = np.concatenate([ys[sel], y[extra]])
                    seen = pd.Series(y_tr).value_counts().reindex(ys[te]).fillna(0).values >= MIN_SEEN
                    t = te[seen]
                    if len(set(ys[t])) < 2:
                        continue
                    P = HEADS["mlp"](np.concatenate([Xs[sel], X[extra]]), y_tr, Xs[t], classes, seed=ev["seed"],
                                     **ev.get("head_kwargs", {}).get("mlp", {}))
                    yp = np.array(classes)[P.argmax(1)]
                    act, act_p = np.isin(ys[t], list(ACTIVITY)), np.isin(yp, list(ACTIVITY))
                    rows.append({"view_id": view, "fold": fi, "budget": n, "max_days": k, "seed": seed,
                                 "n_train_real": len(sel), "mean_days_per_class": float(np.mean(ndays)),
                                 "n_test": len(t), "n_act": int(act.sum()), "n_act_detected": int((act & act_p).sum()),
                                 "n_quiet": int((~act).sum()), "n_false": int((~act & act_p).sum()),
                                 "f1_macro": metrics(ys[t], yp)["f1_macro"]})
    return rows


def main():
    cfg = load_config()
    ev = cfg["evaluation"]
    meta = load_metadata(cfg)
    X = load_features(cfg, DEPLOYED)
    schemes = deployed_schemes(cfg)
    df = meta[meta["readable"] & (meta["synthetic"] | meta["timestamp_utc"].notna())]
    days = df["day_group"].fillna("synthetic").values
    jobs = []
    for view, sub in df.groupby("view_id"):
        pos = df.index.get_indexer(sub.index)
        jobs.append(delayed(eval_view)(view, np.asarray(X[sub.index.values]), sub["class"].values,
                                       days[pos], sub["synthetic"].values, schemes[view], ev))
    raw = pd.DataFrame([r for rs in Parallel(n_jobs=ev["n_jobs"], verbose=5)(jobs) for r in rs])
    out = cfg["results_dir"] / "day_diversity"
    out.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out / "raw.csv", index=False)

    # per view: pool the folds of each (budget, max_days, seed), then average the seeds
    g = raw.groupby(["view_id", "budget", "max_days", "seed"])
    pv = g.agg(f1_macro=("f1_macro", "mean"), days=("mean_days_per_class", "mean"),
               n_act=("n_act", "sum"), det=("n_act_detected", "sum"), n_quiet=("n_quiet", "sum"),
               fa=("n_false", "sum")).reset_index()
    pv = pv.groupby(["view_id", "budget", "max_days"]).mean(numeric_only=True).reset_index()
    pv.to_csv(out / "per_view.csv", index=False)
    summary = pv.groupby(["budget", "max_days"]).agg(
        n_views=("view_id", "nunique"), days_per_class=("days", "mean"), f1_macro=("f1_macro", "mean"),
        act_recall=("det", "sum"), n_act=("n_act", "sum"), false_alarm=("fa", "sum"), n_quiet=("n_quiet", "sum"))
    summary["act_recall"] /= summary.pop("n_act")
    summary["false_alarm"] /= summary.pop("n_quiet")
    summary.reset_index().to_csv(out / "summary.csv", index=False)
    print(summary.to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
