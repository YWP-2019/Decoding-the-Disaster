"""Assess visible damage in the VGI test images."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from damage_assessment.data import load_samples
from damage_assessment.outputs import export_run
from damage_assessment.runner import run_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path,
                        default=ROOT.parent / "Task1_CVGL/data/splits/photomappers_8780_split.csv")
    parser.add_argument("--image-dir", type=Path, default=os.getenv("VGI_IMAGE_DIR") or "data/VGI")
    parser.add_argument("--expected", type=int, default=1756, help="Expected test count before --limit")
    parser.add_argument("--out", "--output-dir", type=Path, default=os.getenv("VGI_OUTPUT_DIR") or None,
                        help="Dedicated run directory, reusable only with the same input and model")
    parser.add_argument("--use-description", action="store_true", help="Enable optional text context")
    parser.add_argument("--metadata", type=Path, help="CSV or XLSX with original filenames and Description")
    parser.add_argument("--allow-missing-descriptions", action="store_true")
    parser.add_argument("--model", default=os.getenv("VLM_MODEL", "").strip())
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--limit", type=int, help="Take the first N selected queries in numeric gid order")
    parser.add_argument("--check-only", action="store_true", help="Check input files without sending a request")
    parser.add_argument("--no-excel", action="store_true", help="Export JSONL only")
    args = parser.parse_args()
    if min(args.workers, args.expected, args.attempts) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("All counts must be positive.")
    if not args.use_description and (args.metadata or args.allow_missing_descriptions):
        parser.error("Enable --use-description to use metadata options.")
    metadata = None
    if args.use_description:
        metadata = args.metadata or os.getenv("VGI_METADATA_FILE")
        if not metadata:
            parser.error("Supply --metadata or set VGI_METADATA_FILE for the optional text mode.")
        metadata = Path(metadata).expanduser()
    try:
        samples = load_samples(args.split.expanduser(), args.image_dir.expanduser(), expected=args.expected,
                               metadata=metadata, allow_missing=args.allow_missing_descriptions)
        selected = samples[:args.limit]
        print(f"Test images: {len(samples)} | Selected: {len(selected)} | "
              f"With text: {sum(bool(s.description) for s in selected)}")
        if args.check_only:
            print("Files and metadata checked. No images sent.")
            return
        base = os.getenv("VLM_BASE_URL", "").strip()
        key = os.getenv("VLM_API_KEY", "").strip()
        if not all((base, key, args.model, args.out)):
            parser.error("Set VLM_API_KEY, VLM_BASE_URL, VLM_MODEL (or --model), and --out.")
        from openai import OpenAI
        import PIL.Image  # Check dependencies before starting a new run.
        if not args.no_excel:
            import openpyxl
        folder = args.out.expanduser()
        with OpenAI(api_key=key, base_url=base, max_retries=0, timeout=180.0) as client:
            run_batch(client, selected, folder, model=args.model, endpoint=base,
                      effort=os.getenv("VLM_REASONING_EFFORT", "").strip() or None,
                      workers=args.workers, attempts=args.attempts)
        export_run(folder, excel=not args.no_excel)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
