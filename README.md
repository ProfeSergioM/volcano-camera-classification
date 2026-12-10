# Per-camera classification of volcano surveillance images with frozen foundation-model features

Code for the article *Per-camera classification of volcano surveillance images with frozen self-supervised features* (Morales Méndez, Riquelme Ríos, Hidalgo Bahamonde and Mendoza Vivallo,
submitted to *Earth Science Informatics*). It reproduces the experiments of the article from the
dataset released with it:

> **Dataset:** OVDAS volcano-camera images, labels and frozen features (twenty views, five Chilean
> volcanoes). Zenodo, doi:[dataset DOI]

The method classifies every frame of a fixed surveillance camera into nine scene classes grouped in
three operational groups (not visible, visible without activity, visible with activity). A frozen
DINOv2 ViT-S/14 backbone turns each frame into a 768-dimensional vector (CLS token and mean of patch
tokens), and a small MLP head trained for each camera view maps that vector to the classes of the
view. Everything runs on CPU.

## Installation

```bash
python -m venv venv && source venv/bin/activate
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Download the dataset from Zenodo and unpack it into `data/` (or set `data_dir` in `config.yaml`):

```
data/ovdas_volcano_cameras_v1/
  metadata.csv  views.csv  classes.csv  features/  images_sample/
```

## Reproducing the results

All scripts read `config.yaml`, run from the repository root and write to `results/`. They use the
released features, so no image is needed except for `extract_features.py` and `external_klyu.py`.

| Script | Section of the article | Time on 16 CPU cores |
|---|---|---|
| `scripts/benchmark.py` | Backbone selection; class-grouping schemes | ~30 min (8 backbones × 4 schemes × 2 heads) |
| `scripts/evaluate_deployed.py` | Per-view performance of the deployed configuration | ~2 min |
| `scripts/temporal_validation.py` | Generalization to unseen days | ~15 min |
| `scripts/temporal_validation.py --backbone <name> --scheme S9` | "New days" column of the backbone table | ~15 min per backbone |
| `scripts/external_klyu.py` | External validation (KLYU2017, from its authors; `--head logreg`, `--crop-top 0`) | ~5 min |
| `scripts/joint_training.py` | Per-camera versus shared heads | ~10 min |
| `scripts/new_camera.py` | A new camera: labels needed | ~20 min |
| `scripts/thresholds.py` | Decision thresholds (after `evaluate_deployed.py`) | seconds |
| `scripts/synthetic_ablation.py` | Effect of the synthetic images (Discussion) | ~5 min |
| `scripts/train_heads.py` | Final per-camera heads | ~1.5 min |
| `scripts/extract_features.py` | Feature extraction (checks the released features on the image sample) | ~2 min |

`figures/src/` contains the scripts of the figures of the article and the small tables they read
(`figures/src/data/`); run them from the repository root, e.g. `python figures/src/fig_temporal.py`.

The evaluation protocol follows the article: one head per view; classes with fewer than ten real
images in a view are left out of that view; five-fold `StratifiedGroupKFold` with groups = view and
acquisition hour (or calendar day, for the temporal validation); synthetic images only in training;
metrics on real images. The folds depend only on the metadata and the seed, and `metadata.csv` also
stores them (`fold_*` columns), so the partitions can be used with other methods.

## Package

```
vcc/backbones.py   the eight frozen backbones and their input transform
vcc/extract.py     feature extraction
vcc/heads.py       MLP head and linear probe
vcc/evaluate.py    grouping schemes (S9, S8-vis, S8-night, S7), folds and metrics
vcc/data.py        loading of the released dataset
```

## Citation

If you use this code, please cite the article and the dataset (see `CITATION.cff`).

## Licence

Code: MIT (see `LICENSE`). The dataset is released under CC BY 4.0. The pretrained backbones keep
their own licences (DINOv2, SigLIP 2 and ConvNeXt: Apache 2.0 or BSD; DINOv3: DINOv3 License).
