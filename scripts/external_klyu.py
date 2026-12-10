"""External validation on KLYU2017 (Results, "External validation").

KLYU2017 (Korolev et al. 2021, Remote Sensing 13:4747) holds 15,000 daytime images of Klyuchevskoy
from one fixed camera in three balanced classes (unclear, clear, active), which map onto the three
operational groups. The dataset is available from its authors and is not redistributed here; set
`klyu_dir` in config.yaml. The images carry a timestamp banner, so the top `--crop-top` fraction of
every image is removed before feature extraction (same crop for all classes).

Frozen DINOv2 ViT-S/14 features, MLP head (or linear probe), five-fold StratifiedGroupKFold with
groups = acquisition day.

Usage: python scripts/external_klyu.py                       # MLP, banner removed (top 10%)
       python scripts/external_klyu.py --head logreg
       python scripts/external_klyu.py --crop-top 0          # banner kept
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from vcc.backbones import DEPLOYED
from vcc.data import ROOT, load_config
from vcc.extract import extract
from vcc.heads import HEADS

CLASSES = ["unclear", "clear", "active"]           # not visible / visible, no activity / activity
DATE_RE = re.compile(r"KLYU_(\d{8})\d{6}")


def build_index(data_dir: Path) -> pd.DataFrame:
    rows = []
    for c in CLASSES:
        for p in sorted((data_dir / c).glob("*.jpg")):
            m = DATE_RE.search(p.name)
            rows.append({"path": p, "class": c, "day": m.group(1) if m else "unknown"})
    if not rows:
        raise SystemExit(f"no images under {data_dir}")
    return pd.DataFrame(rows)


def main(a):
    cfg = load_config()
    ex = cfg["extraction"]
    data_dir = Path(cfg["klyu_dir"]).expanduser()
    data_dir = data_dir if data_dir.is_absolute() else ROOT / data_dir
    out = cfg["results_dir"] / "external_klyu"
    out.mkdir(parents=True, exist_ok=True)
    index = build_index(data_dir)
    print(f"{len(index)} images, {index['day'].nunique()} days")

    cache = out / f"features_{DEPLOYED}_crop{int(round(a.crop_top * 100)):02d}.npz"
    if cache.exists():
        f = np.load(cache)
        X, ok = f["X"], f["ok"]
    else:
        X, ok, _ = extract(index["path"], DEPLOYED, ex["img_size"], ex["batch_size"], ex["num_workers"],
                           ex["torch_threads"], crop_top=a.crop_top)
        np.savez(cache, X=X, ok=ok)
    df, X = index[ok].reset_index(drop=True), X[ok]
    y, groups = df["class"].to_numpy(), df["day"].to_numpy()

    # the MLP results of the article were obtained with 16 PyTorch threads; other thread counts change
    # the floating-point order of the training and move accuracy by a few tenths of a point
    import torch
    torch.set_num_threads(16)
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=cfg["evaluation"]["seed"])
    pred = np.empty(len(df), dtype=object)
    for tr, te in skf.split(X, y, groups):
        P = HEADS[a.head](X[tr], y[tr], X[te], CLASSES, seed=cfg["evaluation"]["seed"])
        pred[te] = np.array(CLASSES)[P.argmax(1)]
    pred = pred.astype(str)
    res = {"head": a.head, "crop_top": a.crop_top, "n_images": int(len(df)),
           "accuracy": round(float(accuracy_score(y, pred)), 4),
           "macro_f1": round(float(f1_score(y, pred, labels=CLASSES, average="macro")), 4),
           "f1_per_class": dict(zip(CLASSES, np.round(f1_score(y, pred, labels=CLASSES, average=None), 4).tolist())),
           "confusion_rows_true_cols_pred": CLASSES,
           "confusion_matrix": confusion_matrix(y, pred, labels=CLASSES).tolist()}
    name = f"metrics_{a.head}_crop{int(round(a.crop_top * 100)):02d}.json"
    (out / name).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"-> {out / name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", choices=list(HEADS), default="mlp")
    ap.add_argument("--crop-top", type=float, default=0.10)
    main(ap.parse_args())
