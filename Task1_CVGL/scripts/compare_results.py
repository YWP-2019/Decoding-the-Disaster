#!/usr/bin/env python3
"""Compare a fresh evaluation with the reference results shipped in results/.

  python scripts/evaluate.py --weights /path/to/GRDisaster_weights --out /tmp/check
  python scripts/compare_results.py /tmp/check

Top-10 lists are compared byte for byte. Where they differ, the script reports how many queries have
a different rank-1 retrieval. Recall tables are compared value by value.
"""
import csv
import filecmp
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def top1(path):
    return {r["query_gid"]: r["retrieved_gid"] for r in csv.DictReader(open(path)) if r["rank"] == "1"}


def table(path, keys):
    return {tuple(r[k] for k in keys): r for r in csv.DictReader(open(path))}


def main():
    new = sys.argv[1] if len(sys.argv) > 1 else sys.exit(__doc__)
    ref = os.path.join(ROOT, "results")
    ok = True
    for fn in sorted(os.listdir(os.path.join(new, "predictions"))):
        a, b = os.path.join(new, "predictions", fn), os.path.join(ref, "predictions", fn)
        if not fn.endswith("_top10.csv") or not os.path.isfile(b):
            continue
        if filecmp.cmp(a, b, shallow=False):
            print(f"identical   {fn}")
        else:
            ta, tb = top1(a), top1(b)
            n = sum(ta[q] != tb.get(q) for q in ta)
            ok = False
            print(f"DIFFERENT   {fn}: {n} of {len(ta)} queries have another rank-1 retrieval")
    for fn, keys in (("recall_branches.csv", ("backbone", "branch", "protocol")),
                     ("recall_vgi_localization.csv", ("backbone", "system"))):
        a, b = os.path.join(new, "tables", fn), os.path.join(ref, "tables", fn)
        if not (os.path.isfile(a) and os.path.isfile(b)):
            continue
        ta, tb = table(a, keys), table(b, keys)
        for k, row in ta.items():
            if k not in tb:
                continue
            diff = {m: (row[m], tb[k][m]) for m in ("R@1", "R@5", "R@10", "R@1%") if row[m] != tb[k][m]}
            if diff:
                ok = False
                print(f"DIFFERENT   {fn} {k}: " + ", ".join(f"{m} {x} (reference {y})" for m, (x, y) in diff.items()))
        print(f"checked     {fn}: {len(set(ta) & set(tb))} rows")
    print("\nall identical" if ok else "\ndifferences found (see above)")


if __name__ == "__main__":
    main()
