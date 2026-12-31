"""Build a Task 2 candidate table from ranked Task 1 predictions."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spatial_reasoning.data import PAIR_FIELDS, prepare_pairs, write_csv


def main():
    task1 = Path(__file__).resolve().parents[2] / "Task1_CVGL"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=task1 / "data/splits/photomappers_8780_split.csv")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rankings", type=Path, help="Task 1 top-k CSV (defaults to DINOv3-L fusion + Sinkhorn)")
    group.add_argument("--legacy-pairs", type=Path, help="Existing filename pairs, CSV or XLSX")
    parser.add_argument("--descriptions", type=Path, help="Optional file with VGI_query_image,Description")
    parser.add_argument("--expected", type=int, default=1756, help="Expected number of unique test queries")
    parser.add_argument("--output", type=Path, default=Path("runs/pairs.csv"))
    args = parser.parse_args()
    if not args.legacy_pairs and not args.rankings:
        args.rankings = task1 / "results/predictions/dinov3l_fusion_sinkhorn_top10.csv"
    if any(p and args.output.resolve() == p.resolve()
           for p in (args.split, args.rankings, args.legacy_pairs, args.descriptions)):
        parser.error("Use a distinct output CSV to protect the inputs")
    if args.output.suffix.lower() != ".csv":
        parser.error("--output must be a CSV file")
    try:
        pairs = prepare_pairs(args.split, rankings=args.rankings, legacy_pairs=args.legacy_pairs,
                              descriptions=args.descriptions, expected=args.expected)
        write_csv(args.output, PAIR_FIELDS, pairs)
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
    matches = sum(row["query_gid"] == row["retrieved_gid"] for row in pairs)
    print(f"{args.output} | {len(pairs)} queries | {matches} matches | {len(pairs)-matches} non-matches")
    print(f"Queries with descriptions: {sum(bool(row['Description']) for row in pairs)}")


if __name__ == "__main__":
    main()
