"""Extracts frozen features from image files listed in metadata.csv.

The released dataset already contains the features of the eight backbones for all 109,822 images,
so this script is needed only to extract other backbones or to check the released features on the
image sample. Images are looked up as <images_root>/<sample_path>.

Usage: python scripts/extract_features.py --backbone dinov2_vits14_reg --sample
       (writes results/features/<backbone>_sample.npy and compares it with the released features)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vcc.backbones import BACKBONES, DEPLOYED
from vcc.data import load_config, load_features, load_metadata
from vcc.extract import extract


def main(backbone, images_root):
    cfg = load_config()
    ex = cfg["extraction"]
    meta = load_metadata(cfg)
    sub = meta[meta["in_sample"]]
    root = Path(images_root) if images_root else cfg["data_dir"]
    X, ok, rate = extract([root / p for p in sub["sample_path"]], backbone, ex["img_size"],
                          ex["batch_size"], ex["num_workers"], ex["torch_threads"])
    out = cfg["results_dir"] / "features"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{backbone}_sample.npy", X)
    print(f"{len(sub)} images, {int((~ok).sum())} unreadable, {rate:.1f} images/s -> {out}")
    try:
        ref = np.asarray(load_features(cfg, backbone)[sub["image_id"].values])
        err = np.abs(X[ok] - ref[ok]).max()
        print(f"max |difference| with the released features: {err:.2e}")
    except SystemExit:
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", default=DEPLOYED, choices=list(BACKBONES))
    ap.add_argument("--images-root", help="folder that contains images_sample/ (default: data_dir)")
    a = ap.parse_args()
    main(a.backbone, a.images_root)
