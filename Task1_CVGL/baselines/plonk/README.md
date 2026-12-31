# Generative baselines: PLONK ("RFM DINOv2-L", "RFM StreetCLIP")

PLONK (Dufour et al., *Around the World in 80 Timesteps*, CVPR 2025, [code](https://github.com/nicolas-dufour/plonk))
predicts a GPS coordinate from a frozen image embedding with a Riemannian flow-matching head on the
sphere. It uses no reference gallery. We fine-tune the public PLONK heads on the 7,024 training VGI
photos and sample one coordinate for each of the 1,756 test photos.

| Paper row | Embedding | Initial head | Steps | Median (km) | @200 km | Weights |
|---|---|---|--:|--:|--:|---|
| RFM DINOv2-L | DINOv2 ViT-L/14-reg, 1024-d | PLONK YFCC (`yfcc.safetensors`) | 10k | 324.17 | 39.75 | `baselines/plonk/dinov2_l/last.ckpt` |
| RFM StreetCLIP | StreetCLIP CLS, 1024-d | PLONK OSV-5M (`osm.safetensors`) | 10k | 129.34 | 60.93 | `baselines/plonk/streetclip/last.ckpt` |

The per-sample predictions behind the paper numbers are in `results/predictions/plonk_{dinov2_l,streetclip}_test.csv`.
`scripts/geo_metrics.py` computes the table from them.

## Code base

The runs used **DisasterPlonk** at commit `0e5766cc40e75f381ea8b6f08ac6c16601618558`. This is our fork of PLONK
(MIT licence, © 2024 Nicolas Dufour). It adds the `IanDisasterEarth20` embedding dataset used by the configs.
`disasterplonk.patch` holds the changes made for this paper:

- `plonk/train.py`: `PLONK_BASE_WEIGHTS` selects another initial head, and `PLONK_CKPT` evaluates a fine-tuned Lightning checkpoint.
- `plonk/models/module.py`: `PLONK_DUMP_CSV` writes one row per test sample (`gid, pred_lat, pred_lon, gt_lat, gt_lon, distance_km`).
- `plonk/data/datamodule.py`: `drop_last=False` in the val and test loaders, so all 1,756 test photos are scored.

`configs/{exp,dataset}/` hold the experiment and dataset configs; they go into `plonk/configs/{exp,dataset}/`
of the fork. The data root is read from `$GRDISASTER_PLONK_DATA` (the original runs used an absolute path).

## Run

```bash
# 1. data (gid -> coordinates, splits) and embeddings, from the vgi_rsi tree built by scripts/build_dataset.py
python baselines/plonk/prepare_data.py --encoder metadata   --out data/plonk_vgi
python baselines/plonk/prepare_data.py --encoder dinov2     --out data/plonk_vgi
python baselines/plonk/prepare_data.py --encoder streetclip --out data/plonk_vgi   # needs transformers

# 2. DisasterPlonk with the patch; the PLONK base heads osm.safetensors / yfcc.safetensors go to plonk/
git clone <DisasterPlonk> && cd DisasterPlonk && git checkout 0e5766cc && git apply /path/to/disasterplonk.patch
cp -r /path/to/GRDisaster/baselines/plonk/configs/. plonk/configs/
export GRDISASTER_PLONK_DATA=/path/to/GRDisaster/data/plonk_vgi

# 3. fine-tune (exp=our_vgi: DINOv2-L, exp=our_vgi_sc: StreetCLIP)
PYTHONPATH=$PWD/plonk python -m plonk.train exp=our_vgi_sc computer=v100 logger.offline=true \
    mode=traineval trainer.max_steps=10000

# 4. evaluate a checkpoint and dump the per-sample predictions
PLONK_CKPT=/path/to/GRDisaster_weights/baselines/plonk/streetclip/last.ckpt PLONK_DUMP_CSV=plonk_streetclip_test.csv \
PYTHONPATH=$PWD/plonk python -m plonk.train exp=our_vgi_sc computer=v100 logger.offline=true mode=eval
```

The `train.py` of the fork loads the initial head from a fixed path (`plonk/osm.safetensors` for
StreetCLIP and `plonk/yfcc.safetensors` otherwise). Put the files there or set `PLONK_BASE_WEIGHTS`.
Sampling is stochastic, so a re-evaluation gives slightly different per-sample coordinates.
