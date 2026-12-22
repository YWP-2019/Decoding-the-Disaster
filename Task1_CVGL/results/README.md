# Reference results

These files are produced from the released weights. They are the data behind the Task 1 numbers in the paper.

| File | Produced by | Content |
|---|---|---|
| `tables/recall_branches.csv` | `scripts/evaluate.py` | R@1/5/10/1% of every trained branch in its training direction, with both recall protocols (`sample4geo` = training logs / Fig. 4 a–c, `argsort` = fusion scripts) |
| `tables/recall_vgi_localization.csv` | `scripts/evaluate.py` | VGI → {RSI, SVI, fusion, fusion + Sinkhorn} for the four DINO backbones (Fig. 4 d), with the fusion parameters |
| `tables/geolocalization_distance_metrics.csv` | `scripts/geo_metrics.py` | Median and mean error (km) and accuracy within 100 m, 500 m, 1 km, 25 km, 200 km, 750 km and 2,500 km for the ten methods of the paper table |
| `tables/geolocalization_per_query_errors.csv` | `scripts/geo_metrics.py` | One row per method and test photo: true and predicted coordinate, retrieved gid, error in km |
| `predictions/<backbone>_<system>_top10.csv` | `scripts/evaluate.py` | Top-10 retrieval list per test VGI photo (`query_gid, rank, retrieved_gid, score, is_match`). `score` is a cosine similarity (`rsi_only`, `svi_only`), a z-scored fusion score (`fusion`) or a Sinkhorn transport weight (`fusion_sinkhorn`). |
| `predictions/plonk_{dinov2_l,streetclip}_test.csv` | DisasterPlonk with `PLONK_DUMP_CSV` | One sampled coordinate per test photo (`gid, pred_lat, pred_lon, gt_lat, gt_lon, distance_km`) |

Rank 1 of `predictions/dinov3l_fusion_sinkhorn_top10.csv` gives the 1,756 top-ranked VGI–SVI–RSI
triplets of Task 2. 770 of them are correct (`is_match = 1`).

`gid` refers to `data/splits/photomappers_8780_split.csv`, which holds the coordinates, file names
and PhotoMappers keys.
