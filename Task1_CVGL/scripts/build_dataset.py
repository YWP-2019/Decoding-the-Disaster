#!/usr/bin/env python3
"""Build the three CVUSA-format retrieval trees used for training and evaluation.

Input
  data/splits/photomappers_8780_split.csv   gid, split, coordinates, file names (in this repo)
  <dataset-root>/{VGI,SVI,RSI}/<image_name>  the PhotoMappers cross-view dataset, one
                                             "<lat>, <lon>.jpg" file per group and view

Output (symlinks, nothing is copied)
  data/cvformat/vgi_rsi/   query = VGI photo      reference = RSI tile
  data/cvformat/svi_rsi/   query = SVI panorama   reference = RSI tile
  data/cvformat/svi_vgi/   query = SVI panorama   reference = VGI photo

Each tree follows the CVUSA layout that Sample4Geo, TransGeo and SAIG read:
  streetview/panos/<gid>.jpg   query image        (gid zero-padded to 7 digits)
  bingmap/<gid>.jpg            reference image
  bingmap_ori -> bingmap       (SAIG reads bingmap_ori when --polar 0)
  splits/train-19zl.csv        gids 0..7023      rows "bingmap/<gid>.jpg,streetview/panos/<gid>.jpg,"
  splits/val-19zl.csv          gids 7024..8779   (the 1,756 test groups; also the gallery)

VGI source. The released models were trained on the VGI photos as downloaded from PhotoMappers
(--vgi-dir pointing at the output of scripts/download_vgi.py: <vgi-dir>/<split>/<vgi_original_file>).
The dataset release stores them as "<lat>, <lon>.jpg"; that is the default here.
Both variants gave identical evaluation results with the released weights (docs/REPRODUCIBILITY.md).

Usage
  python scripts/build_dataset.py --dataset-root /path/to/Dataset20260630
  python scripts/build_dataset.py --dataset-root /path/to/Dataset20260630 --vgi-dir data/vgi_original
"""
import argparse
import csv
import os
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parents[1]
TREES = {"vgi_rsi": ("VGI", "RSI"), "svi_rsi": ("SVI", "RSI"), "svi_vgi": ("SVI", "VGI")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-root", required=True, help="folder containing VGI/, SVI/ and RSI/")
    ap.add_argument("--split", default=str(ROOT / "data" / "splits" / "photomappers_8780_split.csv"))
    ap.add_argument("--vgi-dir", default=None,
                    help="use the original PhotoMappers downloads (vgi_original_file) instead of VGI/")
    ap.add_argument("--out", default=str(ROOT / "data" / "cvformat"))
    ap.add_argument("--trees", nargs="+", default=list(TREES), choices=list(TREES))
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.split)))
    root = pathlib.Path(a.dataset_root).resolve()
    vgi_dir = pathlib.Path(a.vgi_dir).resolve() if a.vgi_dir else None

    def src(view, r):
        if view == "VGI" and vgi_dir is not None:
            return vgi_dir / r["split"] / r["vgi_original_file"]
        return root / view / r["image_name"]

    missing = [(v, r["gid"]) for r in rows for v in ("VGI", "SVI", "RSI") if not src(v, r).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} images missing, e.g. {missing[:3]} (check --dataset-root / --vgi-dir)")

    for name in a.trees:
        qv, rv = TREES[name]
        tree = pathlib.Path(a.out) / name
        if tree.exists():
            shutil.rmtree(tree)
        for d in ("streetview/panos", "bingmap", "splits"):
            (tree / d).mkdir(parents=True)
        lines = {"train": [], "test": []}
        for r in rows:
            g = f"{int(r['gid']):07d}"
            os.symlink(src(qv, r), tree / "streetview" / "panos" / f"{g}.jpg")
            os.symlink(src(rv, r), tree / "bingmap" / f"{g}.jpg")
            lines[r["split"]].append(f"bingmap/{g}.jpg,streetview/panos/{g}.jpg,")
        (tree / "splits" / "train-19zl.csv").write_text("\n".join(lines["train"]) + "\n")
        (tree / "splits" / "val-19zl.csv").write_text("\n".join(lines["test"]) + "\n")
        os.symlink("bingmap", tree / "bingmap_ori")
        print(f"{name}: query={qv} reference={rv}  train={len(lines['train'])} test={len(lines['test'])}  -> {tree}")


if __name__ == "__main__":
    main()
