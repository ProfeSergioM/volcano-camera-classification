"""Decision thresholds on the probability of activity (Discussion).

The deployed heads decide by argmax. Here the probability of activity, P(activity) = sum of the
probabilities of the activity classes, is thresholded instead, and the out-of-fold probabilities of
scripts/evaluate_deployed.py give, for every threshold, the share of frames with activity that are
missed and the share of frames without activity that raise a false alarm. A per-view threshold is
also chosen with a cost parameter lambda common to all views (missed + lambda * false alarms, in
frames); views without real activity frames stay at argmax.

Outputs (results/thresholds/): curve.csv, per_view_thresholds.csv, confident_errors.csv

Usage: python scripts/thresholds.py    (after scripts/evaluate_deployed.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from vcc.data import load_config
from vcc.evaluate import ACTIVITY


def curve(sub: pd.DataFrame, thrs: np.ndarray) -> pd.DataFrame:
    act = sub.loc[sub["is_activity"], "p_activity"].values
    quiet = sub.loc[~sub["is_activity"], "p_activity"].values
    return pd.DataFrame({
        "threshold": thrs,
        "missed": [float((act < t).mean()) if len(act) else np.nan for t in thrs],
        "false_alarm": [float((quiet >= t).mean()) if len(quiet) else np.nan for t in thrs],
        "n_act": len(act), "n_quiet": len(quiet)})


def argmax_point(sub: pd.DataFrame) -> dict:
    pred_act = sub["pred"].isin(ACTIVITY)
    a = sub["is_activity"]
    return {"missed": float((~pred_act[a]).mean()), "false_alarm": float(pred_act[~a].mean())}


def per_view_thresholds(df: pd.DataFrame, thrs, lams):
    no_act = {v for v, g in df.groupby("view_id") if not g["is_activity"].any()}
    fa_fixed = sum(int(g.loc[~g["is_activity"], "pred"].isin(ACTIVITY).sum())
                   for v, g in df.groupby("view_id") if v in no_act)
    curves = {v: curve(g, thrs) for v, g in df.groupby("view_id") if v not in no_act}
    n_act, n_quiet = int(df["is_activity"].sum()), int((~df["is_activity"]).sum())
    points = []
    for lam in lams:
        missed, fa, chosen = 0, fa_fixed, {}
        for v, c in curves.items():
            m = c["missed"] * c["n_act"]
            f = c["false_alarm"] * c["n_quiet"]
            i = int(np.argmin((m + lam * f).values))
            missed += m.iloc[i]
            fa += f.iloc[i]
            chosen[v] = c.iloc[i]
        points.append({"lambda": lam, "missed": missed / n_act, "false_alarm": fa / n_quiet, "chosen": chosen})
    return points, sorted(no_act)


def main():
    cfg = load_config()
    src = cfg["results_dir"] / "deployed" / "oof.csv"
    if not src.exists():
        raise SystemExit("run scripts/evaluate_deployed.py first")
    df = pd.read_csv(src)
    out = cfg["results_dir"] / "thresholds"
    out.mkdir(parents=True, exist_ok=True)
    thrs = np.round(np.arange(0.0, 1.0001, 0.005), 4)
    cur = curve(df, thrs)
    cur.to_csv(out / "curve.csv", index=False)
    a = argmax_point(df)
    print(f"argmax: missed {a['missed'] * 100:.2f}%, false alarms {a['false_alarm'] * 100:.2f}%")
    for t in (0.05, 0.10, 0.20, 0.50):
        r = cur[np.isclose(cur["threshold"], t)].iloc[0]
        print(f"threshold {t:.2f}: missed {r['missed'] * 100:.2f}%, false alarms {r['false_alarm'] * 100:.2f}%")

    points, no_act = per_view_thresholds(df, thrs, np.geomspace(0.05, 50, 200))
    rec = min(points, key=lambda p: abs(p["false_alarm"] - 0.025))
    rows = [{"view_id": v, "threshold": r["threshold"], "missed": r["missed"], "false_alarm": r["false_alarm"]}
            for v, r in rec["chosen"].items()] + [{"view_id": v, "threshold": np.nan} for v in no_act]
    pd.DataFrame(rows).to_csv(out / "per_view_thresholds.csv", index=False)
    print(f"per-view thresholds (lambda={rec['lambda']:.3g}): missed {rec['missed'] * 100:.2f}%, "
          f"false alarms {rec['false_alarm'] * 100:.2f}%")

    # errors made with high confidence: candidates for label review
    conf = pd.concat([df[~df["is_activity"] & (df["p_activity"] >= 0.95)].assign(type="quiet_as_activity"),
                      df[df["is_activity"] & (df["p_activity"] <= 0.05)].assign(type="activity_as_quiet")])
    conf[["image_id", "view_id", "class", "pred", "p_activity", "type"]].to_csv(out / "confident_errors.csv",
                                                                                 index=False)
    print(f"confident errors: {len(conf)}  -> {out}")


if __name__ == "__main__":
    main()
