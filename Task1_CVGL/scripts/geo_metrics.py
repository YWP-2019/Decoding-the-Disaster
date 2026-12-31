#!/usr/bin/env python3
"""Distance-based geolocalization metrics (median / mean error, accuracy within 100 m ... 2,500 km).

Every method predicts one coordinate per test VGI photo:
  retrieval (DINO)    the coordinate of the top-1 retrieved group      (results/predictions/*_top10.csv)
  generative (PLONK)  the sampled coordinate                            (results/predictions/plonk_*_test.csv)
Error = great-circle (haversine, R = 6,371 km) distance to the true coordinate of the VGI photo.

Note on the retrieval rows: the gallery holds the exact true coordinates of the 1,756 test groups,
so a correct top-1 match has an error of 0 m and the fine thresholds (@100 m, @500 m) are close to R@1.

Outputs
  results/tables/geolocalization_distance_metrics.csv   one row per method (the paper table)
  results/tables/geolocalization_per_query_errors.csv   one row per method and test photo

Usage
  python scripts/geo_metrics.py
"""
import argparse
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from grdisaster.retrieval import DISTANCE_THRESHOLDS_KM, distance_summary, haversine_km, threshold_label  # noqa: E402

# (method, type, view input, prediction file)   -- the rows of the paper table, in its order
METHODS = [
    ("DINOv3-B", "retrieval", "VGI-RSI", "dinov3b_rsi_only_top10.csv"),
    ("DINOv3-L", "retrieval", "VGI-RSI", "dinov3l_rsi_only_top10.csv"),
    ("DINOv3-B", "retrieval", "VGI-SVI", "dinov3b_svi_only_top10.csv"),
    ("DINOv3-L", "retrieval", "VGI-SVI", "dinov3l_svi_only_top10.csv"),
    ("DINOv3-B", "retrieval", "VGI-SVI-RSI", "dinov3b_fusion_top10.csv"),
    ("DINOv3-L", "retrieval", "VGI-SVI-RSI", "dinov3l_fusion_top10.csv"),
    ("DINOv3-B", "retrieval", "VGI-SVI-RSI + Sinkhorn", "dinov3b_fusion_sinkhorn_top10.csv"),
    ("DINOv3-L", "retrieval", "VGI-SVI-RSI + Sinkhorn", "dinov3l_fusion_sinkhorn_top10.csv"),
    ("RFM DINOv2-L", "generative", "None", "plonk_dinov2_l_test.csv"),
    ("RFM StreetCLIP", "generative", "None", "plonk_streetclip_test.csv"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", default=os.path.join(ROOT, "results", "predictions"))
    ap.add_argument("--split", default=os.path.join(ROOT, "data", "splits", "photomappers_8780_split.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tables"))
    a = ap.parse_args()

    coord = {int(r["gid"]): (float(r["latitude"]), float(r["longitude"])) for r in csv.DictReader(open(a.split))}
    summary, per_query = [], []
    for method, kind, view, fn in METHODS:
        path = os.path.join(a.predictions, fn)
        if not os.path.isfile(path):
            print(f"missing {path}, skipped")
            continue
        q, pred, retrieved, correct = [], [], [], []
        for r in csv.DictReader(open(path)):
            if kind == "retrieval":
                if int(r["rank"]) != 1:
                    continue
                g, p = int(r["query_gid"]), int(r["retrieved_gid"])
                q.append(g); retrieved.append(p); pred.append(coord[p]); correct.append(int(r["is_match"]))
            else:
                g = int(r["gid"])
                gt = (float(r["gt_lat"]), float(r["gt_lon"]))
                assert np.allclose(gt, coord[g], atol=1e-4), f"{fn}: gid {g} does not match the split coordinates"
                q.append(g); retrieved.append(""); pred.append((float(r["pred_lat"]), float(r["pred_lon"])))
        gt = np.array([coord[g] for g in q]); pr = np.array(pred)
        err = haversine_km(gt[:, 0], gt[:, 1], pr[:, 0], pr[:, 1])
        s = distance_summary(err)
        summary.append(dict(method=method, type=kind, view_input=view, **s,
                            **{"R@1": round(100 * np.mean(correct), 2) if correct else ""},
                            source=os.path.join("results", "predictions", fn)))
        for g, p, rid, e in zip(q, pred, retrieved, err):
            per_query.append([method, kind, view, g, *coord[g], *p, rid, round(float(e), 4)])
        print(f"{method:15} {view:24} " + "  ".join(f"{k}={v}" for k, v in s.items()))

    os.makedirs(a.out, exist_ok=True)
    cols = ["method", "type", "view_input", "n", "median_km", "mean_km",
            *[f"@{threshold_label(t)}" for t in DISTANCE_THRESHOLDS_KM], "R@1", "source"]
    with open(os.path.join(a.out, "geolocalization_distance_metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(summary)
    with open(os.path.join(a.out, "geolocalization_per_query_errors.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "type", "view_input", "query_gid", "gt_lat", "gt_lon", "pred_lat", "pred_lon",
                    "retrieved_gid", "error_km"])
        w.writerows(per_query)
    print(f"\nwrote {a.out}/geolocalization_distance_metrics.csv and geolocalization_per_query_errors.csv")


if __name__ == "__main__":
    main()
