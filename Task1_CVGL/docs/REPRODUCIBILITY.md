# Reproducibility and provenance

This file maps every Task 1 number in the paper to its weights, run, log and command. It also records
how the release was checked.

## 1. Released weights → original runs

All Sample4Geo-type runs (DINO and ConvNeXt) used batch 32, 40 epochs, a cosine schedule with
1 warm-up epoch, AdamW, label smoothing 0.1, AMP, random batches and seed 42. The best checkpoint
was selected by test R@1, evaluated every 4 epochs; this is the Sample4Geo default. The training
date is the date of the run directory. The run directories are named
`<timm model>/<HHMMSS>/`. The log of each run is next to its weights
(`<backbone>/<branch>.log.txt`) and in `docs/training_logs/`.

| Released file | Run (timm model / run id) | Epoch | Test R@1 in log | LR | Sizes (ref / query) | Date |
|---|---|--:|--:|---|---|---|
| `dinov3_l/vgi_rsi.pth` | `vit_large_patch16_dinov3/083345` | 40 | 26.5945 | 1e-4 | 384² / 384² | 2026-07-17 |
| `dinov3_l/svi_vgi.pth` | `vit_large_patch16_dinov3/061946` | 36 | 29.0433 | 1e-5 | 336² / 336×672 | 2026-07-20 |
| `dinov3_l/svi_rsi.pth` | `vit_large_patch16_dinov3/083348` | 36 | 89.0091 | 1e-5 | 336² / 336×672 | 2026-07-17 |
| `dinov3_b/vgi_rsi.pth` | `vit_base_patch16_dinov3/155705` | 36 | 17.2551 | 1e-4 | 384² / 384² | 2026-07-16 |
| `dinov3_b/svi_vgi.pth` | `vit_base_patch16_dinov3/114037` | 24 | 23.1777 | 1e-5 | 336² / 336×672 | 2026-07-18 |
| `dinov3_b/svi_rsi.pth` | `vit_base_patch16_dinov3/034833` | 40 | 81.4920 | 1e-5 | 336² / 336×672 | 2026-07-17 |
| `dinov2_l/vgi_rsi.pth` | `vit_large_patch14_dinov2.lvd142m/131117` | 36 | 22.8360 | 1e-5 | 384² / 384² | 2026-07-20 |
| `dinov2_l/svi_vgi.pth` | `vit_large_patch14_dinov2.lvd142m/061942` | 40 | 26.5945 | 1e-5 | 336² / 336×672 | 2026-07-20 |
| `dinov2_l/svi_rsi.pth` | `vit_large_patch14_dinov2.lvd142m/172244` | 40 | 89.1230 | 1e-5 | 336² / 336×672 | 2026-07-20 |
| `dinov2_b/vgi_rsi.pth` | `vit_base_patch14_dinov2.lvd142m/013857` | 40 | 15.0342 | 1e-5 | 384² / 384² | 2026-07-17 |
| `dinov2_b/svi_vgi.pth` | `vit_base_patch14_dinov2.lvd142m/114033` | 36 | 21.4692 | 1e-5 | 336² / 336×672 | 2026-07-18 |
| `dinov2_b/svi_rsi.pth` | `vit_base_patch14_dinov2.lvd142m/033035` | 40 | 83.5991 | 1e-5 | 336² / 336×672 | 2026-07-17 |
| `convnext_b/vgi_rsi.pth` | `convnext_base.fb_in22k_ft_in1k_384/041232` (from `init/convnext_b_cvusa.pth`), `weights_end.pth`¹ | 40 | 6.3212 | 1e-3 | 384² / 384² | 2026-07-16 |
| `convnext_b/svi_vgi.pth` | `convnext_base.fb_in22k_ft_in1k_384/125330` | 36 | 8.2574 | 1e-3 | 384² / 384×768 | 2026-07-20 |
| `init/convnext_b_cvusa.pth` | Sample4Geo ConvNeXt-B trained on CVUSA (R@1 98.29), initialisation of `convnext_b/vgi_rsi` | 32 | – | – | 384² / 140×768 | – |
| `baselines/transgeo/vgi_rsi.pth.tar` | TransGeo from scratch, `model_best` | – | 3.82 | 1e-4 | 256² / 256² | 2026-07 |
| `baselines/transgeo/svi_vgi.pth.tar` | TransGeo from scratch, `model_best` | – | 5.18 | 1e-4 | 256² / 256×512 | 2026-07 |
| `baselines/saig_d/vgi_rsi/` | SAIG-D fine-tuned from the official CVUSA checkpoint | – | 3.13 | 1e-4 | 256² / 256² | 2026-07 |
| `baselines/saig_d/svi_vgi/` | SAIG-D from the ImageNet backbone | – | 3.13 | 1e-4 | 256² / 128×512 | 2026-07 |
| `baselines/plonk/dinov2_l/last.ckpt` | PLONK head fine-tuned on DINOv2-L embeddings, 10k steps | – | – | 8e-4 | – | 2026-07-21 |
| `baselines/plonk/streetclip/last.ckpt` | PLONK head fine-tuned on StreetCLIP embeddings, 10k steps | – | – | 8e-4 | – | 2026-07-21 |

¹ Epochs 32 and 40 of this run tie at R@1 6.3212. Sample4Geo only saves on a strict improvement,
so `weights_e32_6.3212.pth` is the "best" file. The paper reports the epoch-40 values
(R@5 15.32, R@10 22.38, R@1% 29.39), so the final weights (`weights_end.pth`) are released. Two other
runs have a tie as well: DINOv2-L VGI–RSI (epochs 36 and 40) and DINOv3-L SVI–RSI (epochs 36 and 40).
For both, the paper reports epoch 36, which is the released file.

Runs that are *not* released because they are not in the paper:

- the learning-rate ablations DINOv2-B VGI–RSI at 1e-4 (R@1 7.63) and DINOv3-B VGI–RSI at 1e-5 (13.27);
- ConvNeXt-B VGI–RSI from scratch (5.81);
- TransGeo and SAIG-D variants with the other initialisation.

The single-branch runs were trained with the original Sample4Geo repository
([Skyy93/Sample4Geo](https://github.com/Skyy93/Sample4Geo) @ `498c651`). Environment variables
replaced its hard-coded configuration. The complete diff is in
`docs/provenance/sample4geo_upstream_498c651.patch`; every run directory also held a copy of the
`train_cvusa.py` that produced it. `scripts/train.py` is that script with command-line flags instead
of environment variables. It uses the same `Configuration` values and the same training loop.

| Original environment variable | `scripts/train.py` |
|---|---|
| `CVGEO_S4G_MODEL` | `--backbone` (→ timm name, `grdisaster/zoo.py`) |
| `CVGEO_CVUSA_ROOT` | `--data` |
| `CVGEO_IMG_SIZE`, `CVGEO_GROUND_SQUARE=1`, `CVGEO_GROUND_HW=H,W` | `--img-size`, `--ground-hw` (defaults per branch) |
| `CVGEO_DYNAMIC=1` | dynamic position embedding for `svi_*` branches of ViTs |
| `CVGEO_LR`, `CVGEO_BATCH=32`, `CVGEO_EPOCHS=40` | `--lr` (default per backbone and branch), `--batch-size`, `--epochs` |
| `CVGEO_CUSTOM_SAMPLING=0` | always off (random batches) |
| `CVGEO_GRAD_CKPT=1` | on by default for ViTs (memory only) |
| `CVGEO_S4G_CKPT` | `--checkpoint-start` |

## 2. Paper numbers → commands

| Paper item | Command | Output |
|---|---|---|
| Fig. 4 (a)–(c), single branches, Sample4Geo protocol | `scripts/evaluate.py` | `results/tables/recall_branches.csv` |
| Fig. 4 (d), VGI–SVI–RSI fusion ± Sinkhorn | `scripts/evaluate.py` | `results/tables/recall_vgi_localization.csv` |
| Distance table (median, mean, @100 m … @200 km) | `scripts/geo_metrics.py` | `results/tables/geolocalization_distance_metrics.csv` |
| Task 2 input (1,756 top-ranked triplets, 770 correct) | `scripts/evaluate.py` | `results/predictions/dinov3l_fusion_sinkhorn_top10.csv` (rank 1) |
| TransGeo / SAIG-D rows of Fig. 4 | `baselines/{transgeo,saig}/run.sh` | native logs |
| RFM rows of the distance table | `baselines/plonk/` | `results/predictions/plonk_*_test.csv` |

**Fusion parameters.** The parameters are w = 0.6 for DINOv3-L, DINOv3-B and DINOv2-B and w = 0.5
for DINOv2-L, with Sinkhorn temperature t = 0.3 and 50 iterations (`grdisaster/zoo.py`). They were
chosen on the 1,756 test groups; the original sweeps covered w ∈ [0.3, 0.7] and t ∈ [0.1, 0.3]. The
benchmark has no separate validation split. Checkpoint selection (best test R@1) has the same caveat.

**Two recall protocols.** The single-branch numbers come from Sample4Geo's own evaluation in the
training logs. The fusion numbers come from the fusion scripts. The two differ slightly:

| | Sample4Geo protocol (`recall_sample4geo`) | Fusion protocol (`recall_at_k`) |
|---|---|---|
| used for | single branches (training logs, Fig. 4 a–c) | VGI localization systems (Fig. 4 d, Table 3) |
| rank of the true match | number of gallery items with a *strictly higher* similarity | position in `argsort(-similarity)` |
| R@1% | k = ⌊1,756 / 100⌋ = 17 | k = round(17.56) = 18 |

Both are computed by `scripts/evaluate.py`.

**Direction of the "VGI→SVI" numbers.** The `svi_vgi` branch is trained with SVI as query and VGI as
reference. Fig. 4 (b) and the training logs report SVI→VGI. In the fusion and in the distance
table, the same model is used in the other direction (query VGI, gallery SVI), because the VGI photo
is what is localized. `results/tables/recall_branches.csv` gives the former and
`recall_vgi_localization.csv` (`VGI-SVI`) the latter.

## 3. Verification of this release

Checked on 2026-12-22 with the copied weights and the code of this repository (1× V100, the
environment of `requirements.txt`):

1. **Dataset.** `scripts/build_dataset.py --vgi-dir <original downloads>` reproduces the trees of the
   original runs exactly. All 3 × 2 × 8,780 link targets are identical, and the split files are
   byte-identical. The split file matches the gid ↔ file ↔ coordinate mapping behind all reported
   numbers.
2. **VGI localization.** `scripts/evaluate.py` reproduces all 16 rows of
   `results/tables/recall_vgi_localization.csv` (4 backbones × {RSI only, SVI only, fusion,
   + Sinkhorn}) exactly, against the numbers of the original fusion runs. The 8 DINOv3 top-10
   lists are **byte-identical** to the original prediction files (the source of the distance table).
3. **Single branches.** All 14 Sample4Geo-type branches agree with the training log at the released
   epoch to within one query (≤ 0.06 points): see `results/tables/branches_log_vs_reevaluation.csv`.
   Five branches match exactly. The logs come from the evaluation during training, with the model
   wrapped in DataParallel on 2–4 GPUs, eval batch 128 and AMP. The release check runs on one GPU
   with batch 64. Under AMP, the features then differ in the last bits, which can move a near-tie.
4. **Distance metrics.** `scripts/geo_metrics.py` reproduces the median, mean and all thresholds of
   the ten methods exactly.
5. **VGI from the dataset release.** Building the trees from `<dataset-root>/VGI/` instead of the
   original downloads gives byte-identical top-10 lists and identical recall for every backbone.
6. **Training.** `scripts/train.py` was run for one epoch (DINOv3-B, VGI–RSI) to check the full
   training path: data loading, AMP training, evaluation and checkpoint writing. The full 40-epoch
   runs were not repeated for the release.
7. **Baselines.** `transgeo.patch`, `saig.patch` and `disasterplonk.patch` apply cleanly to the listed
   upstream commits (`git apply --check`). TransGeo, SAIG-D and PLONK were not re-run for the release;
   their numbers are taken from the native logs and the PLONK per-sample predictions.

Repeat the check with `bash scripts/reproduce_paper.sh <dataset-root> <weights> [<vgi-original>]`.
