"""Rebuild JSONL and Excel from completed checkpoints, without any model access."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from damage_assessment.outputs import export_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Directory containing run.json and checkpoints/")
    parser.add_argument("--no-excel", action="store_true")
    args = parser.parse_args()
    try:
        export_run(args.run, excel=not args.no_excel)
    except (ValueError, OSError, ImportError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
