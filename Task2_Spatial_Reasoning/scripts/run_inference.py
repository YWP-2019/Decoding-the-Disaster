"""Verify a retrieved SVI/RSI geolocation against each VGI query."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spatial_reasoning.data import check_inputs, load_pairs
from spatial_reasoning.runner import run_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=Path("runs/pairs.csv"))
    parser.add_argument("--image-root", type=Path, required=True, help="Contains VGI/, SVI/ and RSI/")
    parser.add_argument("--out", type=Path, help="One output directory per run. Reuse it only to resume.")
    parser.add_argument("--model", default=os.getenv("VLM_MODEL"), help="Deployment name, defaults to VLM_MODEL")
    parser.add_argument("--use-description", action="store_true", help="Include optional VGI text from Description")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--attempts", type=int, default=3, help="Maximum tries for malformed model responses")
    parser.add_argument("--max-tokens", type=int, help="Default 20000 for images only, 8000 with optional text")
    parser.add_argument("--response-format", choices=("schema", "text"), default="schema")
    parser.add_argument("--limit", type=int, help="Take the first N pairs for a separate smoke test")
    parser.add_argument("--check-only", action="store_true", help="Check files and input coverage without API calls")
    args = parser.parse_args()
    for number in (args.limit, args.workers, args.attempts, args.max_tokens):
        if number is not None and number < 1:
            parser.error("Counts and limits must be positive")
    try:
        pairs = load_pairs(args.pairs)[:args.limit]
        check_inputs(pairs, args.image_root, args.use_description)
        if args.check_only:
            print(f"Checked {len(pairs)} triplets. No model requests sent.")
            return
        endpoint = os.getenv("VLM_BASE_URL", "").strip()
        key = os.getenv("VLM_API_KEY", "").strip()
        if not (args.model and endpoint and key and args.out):
            parser.error("Set VLM_BASE_URL, VLM_API_KEY and VLM_MODEL (or --model), and specify --out.")
        if args.pairs.resolve() == (args.out / "pairs.csv").resolve():
            parser.error("Keep the input pairs outside the run directory")
        from openai import OpenAI
        with OpenAI(api_key=key, base_url=endpoint, max_retries=2, timeout=180.0) as client:
            run_batch(client, pairs, args.image_root, args.out, endpoint=endpoint,
                      model=args.model, with_description=args.use_description, workers=args.workers,
                      attempts=args.attempts, max_tokens=args.max_tokens or (8000 if args.use_description else 20000),
                      response_format=args.response_format)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
