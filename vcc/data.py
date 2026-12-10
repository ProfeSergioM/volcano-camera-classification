"""Loading of the dataset released with the paper (metadata, views and precomputed features)."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None) -> dict:
    cfg = yaml.safe_load(Path(path or ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["data_dir"] = Path(cfg["data_dir"]).expanduser()
    if not cfg["data_dir"].is_absolute():
        cfg["data_dir"] = ROOT / cfg["data_dir"]
    cfg["results_dir"] = ROOT / cfg.get("results_dir", "results")
    return cfg


def load_metadata(cfg) -> pd.DataFrame:
    meta = pd.read_csv(cfg["data_dir"] / "metadata.csv", parse_dates=["timestamp_utc"],
                       dtype={"hour_group": str, "day_group": str})
    assert (meta["image_id"].values == np.arange(len(meta))).all(), "metadata.csv must keep its order"
    return meta


def load_views(cfg) -> pd.DataFrame:
    return pd.read_csv(cfg["data_dir"] / "views.csv")


def deployed_schemes(cfg) -> dict:
    return load_views(cfg).set_index("view_id")["deployed_scheme"].to_dict()


def load_features(cfg, backbone: str) -> np.ndarray:
    """(N, D) float32 array aligned with metadata.csv (rows of unreadable images are zeros)."""
    path = cfg["data_dir"] / "features" / f"{backbone}.npy"
    if not path.exists():
        raise SystemExit(f"{path} not found: download the dataset or run scripts/extract_features.py")
    return np.load(path, mmap_mode="r")
