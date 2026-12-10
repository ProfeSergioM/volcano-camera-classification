"""Frozen feature extraction for a list of image files."""

import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from vcc.backbones import BACKBONES, build_backbone, build_transform


class _Images(Dataset):
    """`crop_top`: fraction of the image height removed from the top before the transform."""

    def __init__(self, paths, transform, img_size, crop_top=0.0):
        self.paths, self.transform, self.img_size, self.crop_top = paths, transform, img_size, crop_top

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i]).convert("RGB")
            if self.crop_top:
                w, h = img.size
                img = img.crop((0, round(self.crop_top * h), w, h))
            return self.transform(img), True
        except Exception:                      # unreadable or truncated file
            return torch.zeros(3, self.img_size, self.img_size), False


def extract(paths, backbone, img_size=224, batch_size=32, num_workers=4, torch_threads=0, crop_top=0.0):
    """Returns (features (N, D) float32, readable (N,) bool, images per second)."""
    if torch_threads:
        torch.set_num_threads(torch_threads)
    model = build_backbone(backbone, img_size)
    loader = DataLoader(_Images(list(map(str, paths)), build_transform(BACKBONES[backbone], img_size),
                                img_size, crop_top), batch_size=batch_size, num_workers=num_workers)
    feats, oks = [], []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for x, ok in tqdm(loader, desc=backbone):
            feats.append(model(x).float().numpy())
            oks.append(ok.numpy())
    rate = len(paths) / (time.perf_counter() - t0)
    X, ok = np.concatenate(feats).astype(np.float32), np.concatenate(oks).astype(bool)
    X[~ok] = 0.0
    return X, ok, rate
