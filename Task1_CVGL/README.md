# 🌍 GRDisaster · Task 1 — Cross-View Geolocalization (CVGL)

This directory contains the code for **Task 1** of [GRDisaster](../README.md).

> *Decoding the Disaster: Multi-Task Geospatial Reasoning with Vision-Language Models and Crowdsourced Imagery for Disaster Mapping*

Given a crowdsourced disaster image from PhotoMappers (**VGI**), the retrieval models search a gallery of georeferenced Google Street View panoramas (**SVI**) and Bing remote sensing imagery (**RSI**). The top-ranked location provides a candidate VGI–SVI–RSI triplet for verification in [Task 2](../Task2_Spatial_Reasoning/).

The **PLONK** baselines use Riemannian flow matching (RFM) to predict coordinates directly from the VGI image without a reference gallery.

## 🧭 Method

- **Cross-view retrieval.** We evaluate DINOv2 and DINOv3 backbones for cross-view geolocalization using the contrastive learning framework of [Sample4Geo](https://github.com/Skyy93/Sample4Geo). Three retrieval branches are trained independently, including VGI–RSI, VGI–SVI and SVI–RSI.

- **Multi-view fusion.** Building on our previous work on [StaGeo and TriGeo](https://doi.org/10.1080/13658816.2025.2524857), we integrate complementary geographic information from VGI, SVI and RSI through a weighted combination of normalized cross-view similarity scores.

- **Sinkhorn re-ranking.** We further refine the fused similarity scores using Sinkhorn normalization to account for the one-to-one correspondence between queries and reference locations in the benchmark.

- **Generative geolocalization.** We also evaluate reference-free probabilistic geolocalization using [PLONK](https://github.com/nicolas-dufour/plonk) with DINOv2-L and StreetCLIP embeddings.

Multi-view fusion and Sinkhorn re-ranking require no additional training.

## ⚙️ Installation

Run the following commands from the repository root. Run all subsequent commands from `Task1_CVGL/`.

```bash
cd Task1_CVGL
conda create -n grdisaster python=3.13
conda activate grdisaster
python -m pip install -r requirements.txt
python -m pip install -e .
```

## 📂 Data Preparation

See the [main README](../README.md) for dataset access. Place the benchmark split file at `data/splits/photomappers_8780_split.csv`. The scripts use it to match image filenames with coordinates and train/test assignments.

Set `--dataset-root` to the directory containing `VGI/`, `SVI/` and `RSI/`. The following command creates symbolic links under `data/cvformat/` for each retrieval branch.

```bash
python scripts/build_dataset.py --dataset-root /path/to/dataset
```

<details>
<summary>Optional · Use the Original PhotoMappers Images</summary>

To download the original VGI images and use them with the same SVI and RSI references, run these commands instead.

```bash
python scripts/download_vgi.py --out data/vgi_original
python scripts/build_dataset.py --dataset-root /path/to/dataset --vgi-dir data/vgi_original
```

</details>

## 🧩 Model Weights

For evaluation with existing checkpoints, organize the files as `<weights>/<backbone>/<branch>.pth`. The DINOv3-L example below uses the following files for VGI localization.

```text
GRDisaster_weights/
└── dinov3_l/
    ├── vgi_rsi.pth
    └── svi_vgi.pth
```

The optional `svi_rsi.pth` checkpoint is used for separate SVI–RSI retrieval evaluation.

## 🚀 Training and Evaluation

### Evaluate Existing Checkpoints

```bash
python scripts/evaluate.py --weights /path/to/GRDisaster_weights --backbones dinov3_l
python scripts/geo_metrics.py
```

The evaluation script saves ranked candidates in `results/predictions/` and recall tables in `results/tables/`. The distance script reads available prediction files and reports mean and median geolocation errors, accuracy at different distance thresholds and per-query errors.

### Train Your Own Models

```bash
python scripts/train.py --backbone dinov3_l --branch vgi_rsi
python scripts/train.py --backbone dinov3_l --branch svi_vgi
python scripts/evaluate.py --weights runs --backbones dinov3_l
python scripts/geo_metrics.py
```

The training script saves checkpoints and logs under `runs/<backbone>/<branch>/`. See [zoo.py](grdisaster/zoo.py) for backbone settings, image sizes, learning rates and fusion parameters.

### Baselines

The ConvNeXt-B baseline uses the same training scripts. For the VGI–RSI branch, provide the CVUSA initialization checkpoint.

```bash
python scripts/train.py --backbone convnext_b --branch vgi_rsi \
    --checkpoint-start /path/to/GRDisaster_weights/init/convnext_b_cvusa.pth
python scripts/train.py --backbone convnext_b --branch svi_vgi
```

For the generative baselines with DINOv2-L and StreetCLIP embeddings, see the [PLONK setup and training instructions](baselines/plonk/README.md).

## 🗂️ Directory Layout

```text
Task1_CVGL/
├── baselines/plonk/     PLONK configurations, data preparation and code patch
├── docs/                Reproducibility notes, provenance and training logs
├── grdisaster/          Model configurations, retrieval, fusion and re-ranking
│   └── sample4geo/      Adapted Sample4Geo components
├── scripts/             Data preparation, training and evaluation
├── pyproject.toml       Package configuration
└── requirements.txt     Python dependencies
```

## 🔎 Evaluation Notes

- **Data split.** Training and test locations are distinct, although the same disaster event may appear in both subsets.
- **Model selection.** The benchmark has no separate validation split. We selected checkpoints using test R@1 and tuned the fusion weight and Sinkhorn temperature on the test groups.
- **Gallery coverage.** Each query has a matching location in the gallery. Sinkhorn re-ranking may be less effective when multiple images share a location. PLONK operates without a gallery, so its distance metrics should be interpreted in that context.

See [Reproducibility notes](docs/REPRODUCIBILITY.md) for details on the recall protocols used in the training logs and evaluation scripts.

<details>
<summary>Changes to Sample4Geo</summary>

- Updated the image transforms for Albumentations while preserving augmentation ranges and probabilities.
- Added support for square reference images and panoramic queries in the shared ViT encoder.
- Adapted the training script to use branch-specific settings and explicit query sizes.

</details>

## 📚 Acknowledgements and Licensing

We thank GISCorps and the NAPSG Foundation for PhotoMappers and the authors of Sample4Geo, DINOv2, DINOv3, ConvNeXt, TransGeo, SAIG, PLONK and StreetCLIP for their work.

Third-party code and model weights remain subject to their respective licenses. Please follow each imagery provider’s terms of use and attribution requirements.
