# GRDisaster: cross-view geolocalization of crowdsourced disaster photos

This repository contains the code, model weights and predictions for **Task 1 (cross-view geolocalization)** of

> *Decoding the Disaster: Multi-Task Geospatial Reasoning with Vision-Language Models and Crowdsourced
> Imagery for Disaster Mapping* (under review)

**Task.** A crowdsourced disaster photo (**VGI**, from PhotoMappers) must be localized. The model
retrieves the photo's location from a gallery of georeferenced references: a Google **street-view**
panorama (**SVI**) and a Bing **satellite** tile (**RSI**) for each of the 1,756 test locations.
The benchmark has 8,780 VGI–SVI–RSI triplets (7,024 train, 1,756 test). Train and test share no
geolocation.

**Method.**
1. **Branches.** [Sample4Geo](https://github.com/Skyy93/Sample4Geo) contrastive training with a DINO
   backbone. The encoder is shared by query and reference. Each retrieval pair is trained as its own
   branch: VGI–RSI, SVI–VGI and SVI–RSI.
2. **Late fusion.** VGI is localized against both reference views:
   `S = w · z(S_VGI→SVI) + (1 − w) · z(S_VGI→RSI)`, where z is a z-score over the whole matrix.
3. **Sinkhorn re-ranking.** `S` is normalized to a doubly-stochastic matrix (temperature 0.3,
   50 iterations). This uses the one-to-one correspondence between queries and gallery locations in
   the benchmark.

Steps 2 and 3 need no training.

## Results (1,756 test groups, gallery = the same 1,756 groups)

The VGI localization and distance tables are reproduced exactly from the released weights by
`scripts/evaluate.py` and `scripts/geo_metrics.py`. The single-branch table lists the values from the
training logs, as in the paper. The TransGeo and SAIG-D values come from their native logs. See
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

**Single branches** (query → reference, R@1 in %, Sample4Geo evaluation as in the training logs; Fig. 4 a–c).

| Backbone | VGI → RSI | SVI → VGI | SVI → RSI |
|---|--:|--:|--:|
| SAIG-D (baseline) | 3.13 | 3.13 | – |
| TransGeo, DeiT-S (baseline) | 3.82 | 5.18 | – |
| Sample4Geo, ConvNeXt-B (baseline) | 6.32 | 8.26 | – |
| DINOv2-B | 15.03 | 21.47 | 83.60 |
| DINOv3-B | 17.26 | 23.18 | 81.49 |
| DINOv2-L | 22.84 | 26.59 | 89.12 |
| **DINOv3-L** | 26.59 | 29.04 | 89.01 |

The released weights reproduce these values to within one test query (≤ 0.06 points; `results/tables/branches_log_vs_reevaluation.csv`). R@5, R@10 and R@1% are in `results/tables/recall_branches.csv`.

**VGI localization** (query = VGI photo, gallery = 1,756 test locations, in %; Fig. 4 d).

| Backbone | System | R@1 | R@5 | R@10 | R@1% |
|---|---|--:|--:|--:|--:|
| DINOv3-L | VGI-RSI | 26.54 | 50.06 | 58.43 | 66.57 |
| DINOv3-L | VGI-SVI | 29.44 | 49.15 | 58.37 | 65.55 |
| DINOv3-L | VGI-SVI-RSI | 39.12 | 60.59 | 68.79 | 74.66 |
| DINOv3-L | VGI-SVI-RSI + Sinkhorn | **43.85** | **63.84** | **71.13** | **77.11** |
| DINOv3-B | VGI-RSI | 17.26 | 35.48 | 44.25 | 53.08 |
| DINOv3-B | VGI-SVI | 23.58 | 40.43 | 50.40 | 57.97 |
| DINOv3-B | VGI-SVI-RSI | 29.33 | 49.09 | 58.77 | 66.97 |
| DINOv3-B | VGI-SVI-RSI + Sinkhorn | 32.69 | 52.90 | 62.07 | 68.68 |
| DINOv2-L | VGI-RSI | 22.84 | 42.71 | 52.45 | 61.39 |
| DINOv2-L | VGI-SVI | 27.39 | 44.99 | 54.38 | 61.16 |
| DINOv2-L | VGI-SVI-RSI | 35.59 | 55.92 | 63.27 | 70.39 |
| DINOv2-L | VGI-SVI-RSI + Sinkhorn | 40.03 | 59.17 | 66.23 | 72.32 |
| DINOv2-B | VGI-RSI | 15.09 | 33.71 | 41.97 | 50.46 |
| DINOv2-B | VGI-SVI | 20.39 | 37.98 | 45.79 | 53.64 |
| DINOv2-B | VGI-SVI-RSI | 26.48 | 46.41 | 54.84 | 62.24 |
| DINOv2-B | VGI-SVI-RSI + Sinkhorn | 30.92 | 49.26 | 58.20 | 64.98 |

**Distance to the true location** (median / mean error in km, % of photos within the threshold).

| Method | Type | View input | Median | Mean | @100 m | @500 m | @1 km | @25 km | @200 km | @750 km | @2,500 km |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| DINOv3-B | retrieval | VGI-RSI | 381.47 | 747.35 | 17.71 | 18.34 | 19.13 | 23.29 | 37.81 | 68.17 | 93.96 |
| DINOv3-L | retrieval | VGI-RSI | 218.67 | 525.35 | 26.88 | 27.68 | 28.25 | 33.20 | 48.35 | 76.25 | 96.18 |
| DINOv3-B | retrieval | VGI-SVI | 340.37 | 631.42 | 23.86 | 24.60 | 25.11 | 28.59 | 40.43 | 70.39 | 95.10 |
| DINOv3-L | retrieval | VGI-SVI | 193.99 | 545.46 | 29.95 | 31.04 | 31.44 | 35.71 | 50.34 | 75.40 | 96.58 |
| DINOv3-B | retrieval | VGI-SVI-RSI | 206.96 | 547.83 | 30.07 | 30.87 | 31.78 | 35.99 | 49.43 | 74.94 | 95.90 |
| DINOv3-L | retrieval | VGI-SVI-RSI | 65.31 | 390.08 | 39.58 | 40.66 | 41.40 | 45.62 | 58.60 | 81.44 | 98.35 |
| DINOv3-B | retrieval | VGI-SVI-RSI + Sinkhorn | 204.06 | 567.15 | 33.31 | 33.77 | 34.40 | 37.98 | 49.66 | 74.94 | 95.73 |
| DINOv3-L | retrieval | VGI-SVI-RSI + Sinkhorn | 27.29 | 359.49 | 44.42 | 45.33 | 45.96 | 49.72 | 62.19 | 82.12 | 98.12 |
| RFM DINOv2-L | generative | None | 324.17 | 651.50 | 0.00 | 0.00 | 0.00 | 9.45 | 39.75 | 71.58 | 95.50 |
| RFM StreetCLIP | generative | None | 129.34 | 370.66 | 0.00 | 0.00 | 0.06 | 10.76 | 60.93 | 86.56 | 98.23 |

Retrieval methods use a gallery that contains the true locations. The generative PLONK baselines ("RFM") predict coordinates without a gallery.

## Installation

```bash
conda create -n grdisaster python=3.13 && conda activate grdisaster
pip install -r requirements.txt        # versions used for the release check
pip install -e .                       # optional; the scripts also run from the repository root
```

Training used 2–4 V100-32GB GPUs per branch (DataParallel). Evaluation needs one GPU.

## Data

The images are not redistributed. See [data/README.md](data/README.md) for their sources and
licences. The split, coordinates and PhotoMappers keys are in
`data/splits/photomappers_8780_split.csv`.

```bash
python scripts/download_vgi.py --out data/vgi_original                     # original VGI files (optional)
python scripts/build_dataset.py --dataset-root /path/to/Dataset20260630 \
                                --vgi-dir data/vgi_original                # -> data/cvformat/{vgi_rsi,svi_rsi,svi_vgi}
```

## Weights

The weights are distributed separately (**TODO: link to the weights download**). The folder layout is
`<backbone>/<branch>.pth`, with a `SHA256SUMS` file and the training log of every checkpoint:

```
GRDisaster_weights/
  dinov3_l/{vgi_rsi,svi_vgi,svi_rsi}.pth     DINOv3 ViT-L/16   (best model)
  dinov3_b/  dinov2_l/  dinov2_b/            backbone comparison (Fig. 4)
  convnext_b/{vgi_rsi,svi_vgi}.pth           Sample4Geo ConvNeXt-B baseline
  init/convnext_b_cvusa.pth                  CVUSA initialisation of convnext_b/vgi_rsi
  baselines/{transgeo,saig_d,plonk}/         TransGeo, SAIG-D and PLONK baselines
```

For the best system, only `dinov3_l/vgi_rsi.pth` and `dinov3_l/svi_vgi.pth` are needed (2 × 1.2 GB).

## Reproduce

```bash
# evaluate the released weights: branch recall, VGI localization (fusion + Sinkhorn), top-10 lists
python scripts/evaluate.py --weights /path/to/GRDisaster_weights            # all four DINO backbones
python scripts/evaluate.py --weights /path/to/GRDisaster_weights --backbones dinov3_l

# distance metrics (median / mean error, accuracy within 100 m ... 2,500 km) from the predictions
python scripts/geo_metrics.py

# train a branch (writes runs/<backbone>/<branch>/weights_e<epoch>_<R@1>.pth, log.txt, config.json)
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train.py --backbone dinov3_l --branch vgi_rsi --gpus 0,1,2,3
CUDA_VISIBLE_DEVICES=4,5,6,7 python scripts/train.py --backbone dinov3_l --branch svi_vgi --gpus 0,1,2,3
python scripts/evaluate.py --weights runs --backbones dinov3_l             # evaluates your own runs
```

Image sizes and learning rates per backbone and branch are defined in `grdisaster/zoo.py`, and so
are the fusion parameters. All runs used batch size 32 and 40 epochs. Retraining gives numbers close
to the released ones but not identical, because AMP, cuDNN autotuning and DataParallel are not
bit-deterministic. Evaluation from a fixed checkpoint is deterministic.

The CNN baseline (Sample4Geo with ConvNeXt-B) uses the same code:

```bash
python scripts/train.py --backbone convnext_b --branch vgi_rsi --checkpoint-start /path/to/GRDisaster_weights/init/convnext_b_cvusa.pth
python scripts/train.py --backbone convnext_b --branch svi_vgi
```

TransGeo, SAIG-D and the generative PLONK baselines run in their original code bases. The patches,
run scripts and instructions are in [baselines/](baselines/).

## Repository layout

```
grdisaster/
  zoo.py                 every reported configuration (backbones, branches, sizes, LRs, fusion parameters)
  retrieval.py           feature extraction, recall protocols, z-score fusion, Sinkhorn, haversine metrics
  sample4geo/            the parts of Sample4Geo used here (see "Changes vs. Sample4Geo")
scripts/
  download_vgi.py        original VGI photos from PhotoMappers
  build_dataset.py       split file + images -> CVUSA-format retrieval trees
  train.py               train one branch
  evaluate.py            recall tables + top-10 retrieval lists
  geo_metrics.py         distance-based metrics
baselines/               TransGeo, SAIG-D, PLONK (patches + run scripts)
data/splits/             the benchmark split
results/                 tables and predictions behind the paper numbers
docs/                    reproducibility notes, provenance, training logs
```

## Changes vs. Sample4Geo

- `sample4geo/transforms.py` was ported to the albumentations 2.x API. Augmentation ranges and
  probabilities are unchanged.
- `sample4geo/model.py` has an optional `dynamic_img_size` for ViT backbones, so that one shared
  encoder can take square references and 2:1 panoramas.
- `scripts/train.py` is derived from `train_cvusa.py`. It has command-line flags and per-branch
  presets, takes an explicit query size instead of the CVUSA panorama shape, and leaves out GPS and
  similarity sampling, which were not used.
- `torch.load(..., weights_only=False)` is set for torch ≥ 2.6. The checkpoints are plain state dicts.

## Notes and limitations

- **Model selection on the test split.** The benchmark has no separate validation split. As in the
  Sample4Geo default, checkpoints were selected by test R@1 (evaluated every 4 epochs). The fusion
  weight w and the Sinkhorn temperature were also chosen on the test groups.
- **Sinkhorn** assumes the one-to-one correspondence of this benchmark: each test location appears
  exactly once as a query and once in the gallery. Its gains may be smaller when several photos share
  a location.
- **Distance metrics of retrieval methods.** The gallery contains the exact ground-truth coordinates,
  so a correct top-1 match has an error of 0 m. For retrieval, @100 m is therefore close to R@1.
  The generative PLONK baselines use no gallery.
- **Two recall protocols** (training logs vs. fusion scripts) differ slightly in R@1%. See
  [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Licence

**TODO: choose a licence for this code before publication.** No licence has been chosen yet.

Third-party components keep their licences: Sample4Geo, TransGeo (MIT), SAIG (Apache-2.0) and PLONK
(MIT). The released weights are fine-tuned from DINOv3, DINOv2, ConvNeXt (timm) and StreetCLIP, and
the licences of these base models apply to them. The images follow the terms in
[data/README.md](data/README.md).

## Acknowledgements

PhotoMappers (GISCorps & NAPSG Foundation) for the crowdsourced disaster photos;
Sample4Geo (Deuser, Habel & Oswald, ICCV 2023); DINOv2 / DINOv3 (Meta AI); PLONK (Dufour et al., CVPR 2025);
TransGeo (Zhu et al., CVPR 2022); SAIG (Zhu et al.); StreetCLIP (Haas et al.).

## Citation

**TODO: add the BibTeX entry after acceptance.**
