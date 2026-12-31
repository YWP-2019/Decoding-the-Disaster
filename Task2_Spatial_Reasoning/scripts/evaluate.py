"""Evaluate the match decision and, optionally, the 30 ordinal indicators."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spatial_reasoning.data import load_pairs, read_table
from spatial_reasoning.evaluation import evaluate, summarize_groups
from spatial_reasoning.outputs import load_legacy, load_records, write_report
from spatial_reasoning.protocol import NAMES, RUBRIC


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True, type=Path, help="Pairs CSV for exactly the scored queries")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--predictions", type=Path, help="One complete triplet per line in predictions.jsonl")
    source.add_argument("--legacy-json", type=Path, help="Flat JSON list from the original scripts")
    parser.add_argument("--references", type=Path, help="Optional long CSV of 0/1/2 reference labels")
    parser.add_argument("--out", type=Path, required=True, help="New report directory")
    args = parser.parse_args()
    try:
        pairs = load_pairs(args.pairs)
        if args.legacy_json:
            predictions = load_legacy(args.legacy_json, pairs)
        else:
            predictions = list(load_records(args.predictions, pairs).values())
        refs = None
        if args.references:
            refs = read_table(args.references, ("query_gid", "retrieved_gid", "indicator", "score"))
        result = evaluate(pairs, predictions, NAMES, references=refs)
        groups = summarize_groups(predictions, refs, RUBRIC) if refs else None
        write_report(args.out, pairs, predictions, result, groups)
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps({k: v for k, v in result.items() if k != "indicator_scores"}, indent=2))
    if refs:
        scores = result["indicator_scores"]
        print(f"Indicator evaluation on {scores['n_pairs']} referenced triplets")
        print(json.dumps({"macro": scores["macro"], "pooled": scores["pooled"]}, indent=2))
    print(f"Report: {args.out}")


if __name__ == "__main__":
    main()
