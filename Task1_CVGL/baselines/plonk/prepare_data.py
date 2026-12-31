#!/usr/bin/env python3
"""Prepare the PhotoMappers split for the generative PLONK baselines ("RFM" rows of the paper table).

PLONK (Dufour et al., CVPR 2025) predicts a coordinate from a frozen image embedding with a
Riemannian flow-matching head. This script writes what the DisasterPlonk data loader
(plonk.data.data.IanDisasterEarth20) reads:

  <out>/all_20241120.xlsx          ID (= gid), Latitude, Longitude for all 8,780 groups
  <out>/train_80_fixed.csv         7,024 training gids    (rows "RSI/<gid>.jpg,SVI/<gid>.jpg,VGI/<gid>.jpg")
  <out>/val_80_fixed.csv           1,756 test gids
  <out>/VGI_dinov2_embs/<gid>.npy  DINOv2 ViT-L/14-reg CLS embedding (1024-d)   --encoder dinov2
  <out>/street_clip/<gid>.npy      StreetCLIP CLS embedding (1024-d)              --encoder streetclip

The embeddings are computed from the VGI photos of the vgi_rsi tree (scripts/build_dataset.py),
with the same preprocessing as PLONK's own feature extractors:
  dinov2      center crop 1:1, resize 336 (bicubic), ImageNet normalisation, torch.hub dinov2_vitl14_reg
  streetclip  CLIPProcessor of geolocal/StreetCLIP, last_hidden_state[:, 0]

  python baselines/plonk/prepare_data.py --out data/plonk_vgi --encoder metadata
  python baselines/plonk/prepare_data.py --out data/plonk_vgi --encoder dinov2
  python baselines/plonk/prepare_data.py --out data/plonk_vgi --encoder streetclip   # needs transformers
"""
import argparse
import csv
import glob
import os
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]


def metadata(split_csv, out):
    import pandas as pd
    rows = list(csv.DictReader(open(split_csv)))
    meta = []
    for r in rows:   # coordinates exactly as encoded in the image file name
        m = re.match(r"\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)", r["image_name"])
        meta.append({"ID": int(r["gid"]), "Latitude": float(m.group(1)), "Longitude": float(m.group(2))})
    pd.DataFrame(meta).to_excel(out / "all_20241120.xlsx", index=False)
    for split, fn in (("train", "train_80_fixed.csv"), ("test", "val_80_fixed.csv")):
        gids = [int(r["gid"]) for r in rows if r["split"] == split]
        pd.DataFrame([[f"RSI/{g}.jpg", f"SVI/{g}.jpg", f"VGI/{g}.jpg"] for g in gids]).to_csv(
            out / fn, index=False, header=False)
        print(fn, len(gids))


def embed(paths, out_dir, fn, bs):
    import numpy as np
    import torch
    os.makedirs(out_dir, exist_ok=True)
    for i in range(0, len(paths), bs):
        bp = paths[i:i + bs]
        with torch.no_grad():
            e = fn(bp).float().cpu().numpy()
        for p, v in zip(bp, e):
            np.save(os.path.join(out_dir, f"{int(os.path.basename(p)[:-4])}.npy"), v.astype(np.float32))
        if i % (bs * 20) == 0:
            print(f"  {i + len(bp)}/{len(paths)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", choices=["metadata", "dinov2", "streetclip"], required=True)
    ap.add_argument("--out", default=str(ROOT / "data" / "plonk_vgi"))
    ap.add_argument("--split", default=str(ROOT / "data" / "splits" / "photomappers_8780_split.csv"))
    ap.add_argument("--vgi", default=str(ROOT / "data" / "cvformat" / "vgi_rsi" / "streetview" / "panos"),
                    help="VGI photos named <gid>.jpg (query side of the vgi_rsi tree)")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.encoder == "metadata":
        return metadata(a.split, out)

    import torch
    from PIL import Image
    paths = sorted(glob.glob(os.path.join(a.vgi, "*.jpg")))
    print(f"{len(paths)} VGI images")
    if a.encoder == "dinov2":
        import torchvision.transforms as T
        from torchvision.transforms.functional import center_crop
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14_reg").eval().cuda()
        resize = T.Resize(336, interpolation=T.InterpolationMode.BICUBIC)
        norm = T.Compose([T.ToTensor(), T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])

        def prep(p):
            img = Image.open(p).convert("RGB")
            return norm(resize(center_crop(img, min(img.size))))
        embed(paths, out / "VGI_dinov2_embs", lambda bp: model(torch.stack([prep(p) for p in bp]).cuda()), 64)
    else:
        from transformers import CLIPProcessor, CLIPVisionModel
        model = CLIPVisionModel.from_pretrained("geolocal/StreetCLIP").eval().cuda()
        proc = CLIPProcessor.from_pretrained("geolocal/StreetCLIP")

        def run(bp):
            x = proc(images=[Image.open(p).convert("RGB") for p in bp], return_tensors="pt")
            return model(**{k: v.cuda() for k, v in x.items()}).last_hidden_state[:, 0]
        embed(paths, out / "street_clip", run, 32)


if __name__ == "__main__":
    main()
