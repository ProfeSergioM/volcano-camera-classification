"""Trains the final per-camera heads (Method, "Per-camera classification head"): one MLP per view
on all of its images, real and synthetic, with the deployed grouping scheme and DINOv2 ViT-S/14
features. A class enters the head when it has at least ten images, real or synthetic.

Each head is saved as results/heads/<view_id>.pt with its classes and the standardization
statistics, so that a new frame is classified as
    x = backbone(frame); z = (x - mean) / scale; class = classes[argmax(head(z))]

Usage: python scripts/train_heads.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from vcc.backbones import DEPLOYED
from vcc.data import deployed_schemes, load_config, load_features, load_metadata
from vcc.evaluate import apply_scheme, order_classes
from vcc.heads import train_mlp


def main():
    cfg = load_config()
    ev = cfg["evaluation"]
    meta = load_metadata(cfg)
    X = load_features(cfg, DEPLOYED)
    schemes = deployed_schemes(cfg)
    out = cfg["results_dir"] / "heads"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg["extraction"]["torch_threads"])
    for view, sub in meta[meta["readable"]].groupby("view_id"):
        y = apply_scheme(sub["class"].values, schemes[view])
        # deployed heads keep every class with at least `min_per_class` images, real or synthetic, so at
        # views without recorded activity the activity classes are learned from synthetic images only
        total = pd.Series(y).value_counts()
        classes = order_classes(total[total >= ev["min_per_class"]].index)
        m = np.isin(y, classes)
        t0 = time.perf_counter()
        model, scaler = train_mlp(np.asarray(X[sub.index.values[m]]), y[m], classes, seed=ev["seed"],
                                  **ev["head_kwargs"]["mlp"])
        torch.save({"view_id": view, "scheme": schemes[view], "classes": classes, "backbone": DEPLOYED,
                    "state_dict": model.state_dict(), "in_dim": X.shape[1],
                    "scaler_mean": scaler.mean_.astype(np.float32), "scaler_scale": scaler.scale_.astype(np.float32)},
                   out / f"{view}.pt")
        print(f"{view:24s} {schemes[view]:9s} {len(classes)} classes, {m.sum():6d} images, "
              f"{time.perf_counter() - t0:5.1f} s")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
