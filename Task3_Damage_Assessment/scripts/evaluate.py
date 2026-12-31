"""Score a Task 3 run against independently supplied reference annotations."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from damage_assessment.data import test_names
from damage_assessment.evaluation import evaluate
from damage_assessment.outputs import load_scores, write_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="Long JSONL, CSV or XLSX")
    parser.add_argument("--references", type=Path, required=True, help="Long reference scores, full or subset")
    parser.add_argument("--split", type=Path, help="Require prediction names to equal the complete test set")
    parser.add_argument("--out", type=Path, required=True, help="New report directory")
    args = parser.parse_args()
    if args.predictions.resolve() == args.references.resolve():
        parser.error("Predictions and reference annotations must be separate files.")
    try:
        predictions = load_scores(args.predictions)
        references = load_scores(args.references)
        if args.split:
            names = set(test_names(args.split).values())
            if set(predictions) != names:
                parser.error(f"Test set mismatch: {len(names - predictions.keys())} missing, "
                             f"{len(predictions.keys() - names)} extra prediction filenames.")
        metrics = evaluate(predictions, references)
        write_report(args.out, metrics)
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
    print(f"Scored {metrics['n_evaluated']} annotated images among {metrics['n_predictions']} predictions")
    print(json.dumps(metrics["severity"], indent=2, allow_nan=False))
    print(f"Reports: {args.out}")


if __name__ == "__main__":
    main()
