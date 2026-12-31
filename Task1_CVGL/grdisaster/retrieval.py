"""Feature extraction, recall, late fusion, Sinkhorn re-ranking and distance metrics."""
import math
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from .sample4geo.dataset.cvusa import CVUSADatasetEval
from .sample4geo.model import TimmModel
from .sample4geo.trainer import predict
from .sample4geo.transforms import get_transforms_val


class EvalCfg:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    normalize_features = True
    verbose = False


# --------------------------------------------------------------------------------------- models
def load_model(timm_name, weights, img_size, dynamic):
    m = TimmModel(timm_name, pretrained=False, img_size=img_size, dynamic_img_size=dynamic)
    m.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False), strict=True)
    return m.to(EvalCfg.device).eval()


def extract(model, tree, item, img_size, ground_hw, batch_size=64, num_workers=4):
    """L2-normalised features of the test split of a CVUSA-format tree, sorted by gid.

    item = "query" (streetview/panos/, resized to ground_hw) or "reference" (bingmap/, square)."""
    dc = model.get_config()
    sat_tf, grd_tf = get_transforms_val((img_size, img_size), tuple(ground_hw), mean=dc["mean"], std=dc["std"])
    ds = CVUSADatasetEval(tree, "test", item, grd_tf if item == "query" else sat_tf)
    f, ids = predict(EvalCfg(), model, DataLoader(ds, batch_size=batch_size, num_workers=num_workers))
    ids = ids.cpu().numpy()
    order = np.argsort(ids)
    return f.cpu().numpy().astype(np.float32)[order], ids[order]


# --------------------------------------------------------------------------------------- recall
# Two recall protocols appear in the paper; both are kept so every number can be reproduced exactly.
#   recall_sample4geo  Sample4Geo's evaluation, printed in the training logs (single branches, Fig. 4a-c):
#                      similarities on the GPU in fp32, rank = number of gallery items with a strictly
#                      higher similarity than the true match, R@1% uses k = floor(1% of the gallery) = 17.
#   recall_at_k        used for the VGI localization systems (fusion, Sinkhorn; Fig. 4d and Table 3):
#                      rank = position in the argsort of the similarity row, R@1% uses
#                      k = round(1% of the gallery) = 18.
# They differ in R@1% and, through ties / float rounding, in at most a few queries for R@k.
def recall_sample4geo(q, r, q_ids, r_ids, ranks=(1, 5, 10)):
    dev = EvalCfg.device
    qt, rt = torch.as_tensor(q, device=dev), torch.as_tensor(r, device=dev)
    sim = (qt @ rt.T).cpu()
    ref2index = {int(g): i for i, g in enumerate(np.asarray(r_ids))}
    gt = sim[torch.arange(len(q)), torch.as_tensor([ref2index[int(g)] for g in np.asarray(q_ids)])]
    rank = (sim > gt[:, None]).sum(1).numpy()
    out = {f"R@{k}": round(100.0 * np.mean(rank < k), 2) for k in ranks}
    out["R@1%"] = round(100.0 * np.mean(rank < len(r) // 100), 2)
    return out


def recall_at_k(sim, q_ids, g_ids, ranks=(1, 5, 10)):
    """Recall@k (%) of a query x gallery similarity matrix; R@1% uses k = round(1% of the gallery)."""
    q_ids, g_ids = np.asarray(q_ids), np.asarray(g_ids)
    order = np.argsort(-sim, axis=1)
    rank = np.full(sim.shape[0], 10**9, dtype=np.int64)
    for i in range(sim.shape[0]):
        hit = np.where(g_ids[order[i]] == q_ids[i])[0]
        if len(hit):
            rank[i] = hit[0]
    out = {f"R@{k}": round(100.0 * np.mean(rank < k), 2) for k in ranks}
    out["R@1%"] = round(100.0 * np.mean(rank < max(1, round(0.01 * len(g_ids)))), 2)
    return out


# --------------------------------------------------------------------------------------- fusion
def zscore(S):
    """Standardise a whole similarity matrix (one mean / std over all entries)."""
    return (S - S.mean()) / (S.std() + 1e-9)


def late_fusion(sim_svi, sim_rsi, w):
    """S = w * z(S_VGI->SVI) + (1 - w) * z(S_VGI->RSI)."""
    return w * zscore(sim_svi) + (1 - w) * zscore(sim_rsi)


def sinkhorn(S, temp, iters=50):
    """Sinkhorn normalisation of exp(S / temp) to a (near) doubly-stochastic matrix.

    Uses that every query has exactly one matching gallery item and vice versa (1:1 benchmark):
    alternately normalising rows and columns suppresses gallery items that are top-ranked for
    many queries ("hubs")."""
    P = np.exp((S - S.max()) / temp).astype(np.float64)
    for _ in range(iters):
        P /= P.sum(1, keepdims=True) + 1e-12
        P /= P.sum(0, keepdims=True) + 1e-12
    return P


# --------------------------------------------------------------------------------------- geo
EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2, radius=EARTH_RADIUS_KM):
    lat1, lon1, lat2, lon2 = map(np.radians, (np.asarray(lat1, float), np.asarray(lon1, float),
                                              np.asarray(lat2, float), np.asarray(lon2, float)))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return radius * 2 * np.arcsin(np.sqrt(np.minimum(1.0, a)))


DISTANCE_THRESHOLDS_KM = (0.1, 0.5, 1, 25, 200, 750, 2500)


def threshold_label(t_km):
    return f"{int(round(t_km * 1000))}m" if t_km < 1 else f"{int(t_km)}km"


def distance_summary(err_km, thresholds=DISTANCE_THRESHOLDS_KM):
    """Median / mean error (km) and % of predictions within each threshold (<=)."""
    e = np.asarray(err_km, float)
    out = {"n": int(len(e)), "median_km": round(float(np.median(e)), 2), "mean_km": round(float(e.mean()), 2)}
    for t in thresholds:
        out[f"@{threshold_label(t)}"] = round(float(np.mean(e <= t) * 100), 2)
    return out
