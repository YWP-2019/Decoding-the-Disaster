#!/usr/bin/env python3
"""Download the original PhotoMappers VGI photos (the exact files the released models were trained on).

Reads data/splits/photomappers_8780_split.csv and saves each row's download_url (public ArcGIS
attachment of the PhotoMappers services, CC BY-NC 4.0) as <out>/<split>/<vgi_original_file>.
A download is accepted only if its length equals size_bytes and it starts with an image signature.
Re-running skips files that are already complete. Attachments removed from PhotoMappers since 2026
cannot be fetched; they are listed in <out>/failures.csv.

  python scripts/download_vgi.py --out data/vgi_original
  python scripts/build_dataset.py --dataset-root /path/to/Dataset20260630 --vgi-dir data/vgi_original
"""
import argparse
import csv
import os
import pathlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
SIGS = [b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n", b"GIF87a", b"GIF89a", b"BM", b"II*\x00", b"MM\x00*"]
_local = threading.local()


def is_image(b):
    return any(b.startswith(s) for s in SIGS) or (b[:4] == b"RIFF" and b[8:12] == b"WEBP")


def session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers["User-Agent"] = "grdisaster-dataset-fetcher/1.0"
    return _local.s


def fetch(row, out, retries, timeout):
    dest = out / row["split"] / row["vgi_original_file"]
    size = int(row["size_bytes"]) if row["size_bytes"] else None
    if dest.is_file() and (size is None or dest.stat().st_size == size):
        return "skip", ""
    err = ""
    for attempt in range(1, retries + 1):
        try:
            r = session().get(row["download_url"], timeout=timeout)
            if r.status_code != 200:
                err = f"HTTP {r.status_code}"
            elif size and len(r.content) != size:
                err = f"size {len(r.content)} != {size}"
            elif not is_image(r.content):
                err = "not an image"
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(dest.suffix + ".part")
                tmp.write_bytes(r.content)
                tmp.replace(dest)
                return "ok", ""
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
        time.sleep(min(2 ** attempt * 0.5, 8))
    return "fail", err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default=str(ROOT / "data" / "splits" / "photomappers_8780_split.csv"))
    ap.add_argument("--out", default=str(ROOT / "data" / "vgi_original"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=30)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.split)))
    out = pathlib.Path(a.out)
    counts, fails = {"ok": 0, "skip": 0, "fail": 0}, []
    with ThreadPoolExecutor(a.workers) as pool:
        futs = {pool.submit(fetch, r, out, a.retries, a.timeout): r for r in rows}
        for i, f in enumerate(as_completed(futs), 1):
            st, msg = f.result()
            counts[st] += 1
            if st == "fail":
                fails.append({"gid": futs[f]["gid"], "download_url": futs[f]["download_url"], "error": msg})
            if i % 500 == 0 or i == len(rows):
                print(f"{i}/{len(rows)}  " + "  ".join(f"{k}={v}" for k, v in counts.items()), flush=True)
    if fails:
        os.makedirs(out, exist_ok=True)
        with open(out / "failures.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["gid", "download_url", "error"])
            w.writeheader()
            w.writerows(fails)
        print(f"{len(fails)} downloads failed -> {out / 'failures.csv'}")


if __name__ == "__main__":
    main()
