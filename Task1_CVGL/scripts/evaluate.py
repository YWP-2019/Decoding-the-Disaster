#!/usr/bin/env python3
"""Evaluate released (or your own) weights on the 1,756 test groups.

For every backbone this writes
  1. branch recall: each trained branch in its training direction (query -> reference)
       vgi_rsi  VGI -> RSI      svi_rsi  SVI -> RSI      svi_vgi  SVI -> VGI
     with both recall protocols of the paper (see grdisaster/retrieval.py):
       sample4geo  as printed in the training logs (Fig. 4 a-c)
       argsort     as used for the fusion systems
  2. VGI localization: the query is always the VGI photo, the gallery the 1,756 test groups
       rsi_only          VGI -> RSI                    (vgi_rsi branch)
       svi_only          VGI -> SVI                    (svi_vgi branch, used in the reverse direction)
       fusion            w * z(S_svi) + (1 - w) * z(S_rsi)
       fusion_sinkhorn   Sinkhorn(fusion / t), 50 iterations
     and the top-10 retrieval list of each system (input of geo_metrics.py and of Task 2).

Outputs
  results/tables/recall_branches.csv
  results/tables/recall_vgi_localization.csv
  results/predictions/<backbone>_{rsi_only,svi_only,fusion,fusion_sinkhorn}_top10.csv
      columns: query_gid, rank, retrieved_gid, score, is_match  (is_match = retrieved_gid == query_gid)

Usage
  python scripts/evaluate.py --weights /path/to/GRDisaster_weights                 # all DINO backbones
  python scripts/evaluate.py --weights /path/to/GRDisaster_weights --backbones dinov3_l
  python scripts/evaluate.py --weights runs --backbones dinov3_l   # own runs: runs/<backbone>/<branch>/
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from grdisaster import zoo  # noqa: E402
from grdisaster.retrieval import (extract, late_fusion, load_model, recall_at_k,  # noqa: E402
                                  recall_sample4geo, sinkhorn)


def resolve_weights(root, backbone, branch):
    """<root>/<backbone>/<branch>.pth (released layout) or the best weights_e*_<R@1>.pth of a run dir."""
    f = zoo.weight_path(root, backbone, branch)
    if os.path.isfile(f):
        return f
    run = os.path.join(root, backbone, branch)
    ws = glob.glob(os.path.join(run, "weights_e*_*.pth"))
    if ws:
        return max(ws, key=lambda p: float(p.rsplit("_", 1)[1][:-4]))
    return None


def write_top10(path, sim, gids, k=10):
    order = np.argsort(-sim, axis=1)[:, :k]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_gid", "rank", "retrieved_gid", "score", "is_match"])
        for i in range(sim.shape[0]):
            for r, j in enumerate(order[i]):
                w.writerow([int(gids[i]), r + 1, int(gids[j]), round(float(sim[i, j]), 6), int(gids[j] == gids[i])])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="released weights folder or a runs/ folder")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "cvformat"), help="output of build_dataset.py")
    ap.add_argument("--backbones", nargs="+", default=["dinov3_l", "dinov3_b", "dinov2_l", "dinov2_b"],
                    choices=sorted(zoo.BACKBONES))
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4, help="data loader workers")
    ap.add_argument("--save-features", action="store_true",
                    help="also save the test features of every branch to <out>/features/<backbone>_<branch>.npz")
    a = ap.parse_args()

    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "predictions"), exist_ok=True)
    branch_rows, vgi_rows = [], []

    for bb in a.backbones:
        name = zoo.PAPER_NAMES[bb]
        feats = {}
        for branch in (zoo.CNN_BRANCHES if bb == "convnext_b" else zoo.BRANCHES):
            wpath = resolve_weights(a.weights, bb, branch)
            if wpath is None:
                print(f"[{bb}/{branch}] no weights, skipped")
                continue
            c = zoo.branch_cfg(bb, branch)
            m = load_model(c["timm_name"], wpath, c["img_size"], c["dynamic"])
            tree = os.path.join(a.data, branch)
            q, qg = extract(m, tree, "query", c["img_size"], c["ground_hw"], a.batch_size, a.workers)
            r, rg = extract(m, tree, "reference", c["img_size"], c["ground_hw"], a.batch_size, a.workers)
            del m
            torch.cuda.empty_cache()
            assert (qg == rg).all(), "query / reference gid mismatch"
            feats[branch] = (q, r, qg)
            if a.save_features:
                os.makedirs(os.path.join(a.out, "features"), exist_ok=True)
                np.savez(os.path.join(a.out, "features", f"{bb}_{branch}.npz"), query=q, reference=r, gid=qg)
            for proto, rec in (("sample4geo", recall_sample4geo(q, r, qg, rg)), ("argsort", recall_at_k(q @ r.T, qg, rg))):
                branch_rows.append([name, branch, f"{c['query']} -> {c['reference']}", len(qg), proto, *rec.values(),
                                    os.path.relpath(wpath, a.weights)])
                print(f"[{bb}/{branch}] {c['query']}->{c['reference']} ({proto:10}) "
                      + "  ".join(f"{k}={v}" for k, v in rec.items()), flush=True)

        if bb not in zoo.FUSION or not {"vgi_rsi", "svi_vgi"} <= set(feats):
            continue
        vgi_r, rsi, g = feats["vgi_rsi"]          # VGI is the query of the vgi_rsi branch
        svi, vgi_s, g2 = feats["svi_vgi"]         # ... and the reference of the svi_vgi branch
        assert (g == g2).all()
        fw, ft = zoo.FUSION[bb]["w"], zoo.FUSION[bb]["t"]
        sim_rsi, sim_svi = vgi_r @ rsi.T, vgi_s @ svi.T
        fused = late_fusion(sim_svi, sim_rsi, fw)
        systems = {"rsi_only": ("VGI-RSI", sim_rsi), "svi_only": ("VGI-SVI", sim_svi),
                   "fusion": ("VGI-SVI-RSI", fused),
                   "fusion_sinkhorn": ("VGI-SVI-RSI + Sinkhorn", sinkhorn(fused, ft, zoo.SINKHORN_ITERS))}
        for key, (label, S) in systems.items():
            write_top10(os.path.join(a.out, "predictions", f"{bb.replace('_', '')}_{key}_top10.csv"), S, g)
            rec = recall_at_k(S, g, g)
            vgi_rows.append([name, label, len(g), *rec.values(), fw if "fusion" in key else "",
                             ft if key == "fusion_sinkhorn" else ""])
            print(f"[{bb}] VGI localization {label:24} " + "  ".join(f"{k}={v}" for k, v in rec.items()), flush=True)

    with open(os.path.join(a.out, "tables", "recall_branches.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["backbone", "branch", "direction", "n_test", "protocol", "R@1", "R@5", "R@10", "R@1%", "weights"])
        w.writerows(branch_rows)
    with open(os.path.join(a.out, "tables", "recall_vgi_localization.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["backbone", "system", "n_test", "R@1", "R@5", "R@10", "R@1%", "fusion_w", "sinkhorn_t"])
        w.writerows(vgi_rows)
    print(f"\nwrote {a.out}/tables/recall_branches.csv, recall_vgi_localization.csv and predictions/*_top10.csv")


if __name__ == "__main__":
    main()
