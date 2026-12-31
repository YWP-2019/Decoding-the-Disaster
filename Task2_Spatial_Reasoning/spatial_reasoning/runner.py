"""Batch inference with a separate run manifest and one result per triplet."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .data import PAIR_FIELDS, image_paths, write_csv
from .model import infer, request_prompt
from .outputs import load_records, save_json
from .protocol import system_prompt, response_schema


def run_manifest(pairs, image_root, endpoint, prompt, with_description, options):
    """Prevent accidental reuse after candidate, text, model or image changes."""
    inputs = hashlib.sha256()
    for p in pairs:
        item = [p["query_gid"], p["retrieved_gid"], p["VGI_query_image"], p["retrieved_image"]]
        if with_description:
            item.append(p["Description"])
        for path in image_paths(image_root, p):
            stat = path.stat()
            item.extend([stat.st_size, stat.st_mtime_ns])
        inputs.update(json.dumps(item).encode())
    return {"version": 1, "n_queries": len(pairs), "with_description": with_description,
            "temperature": 0, **options, "image_max_side": 1024,
            "endpoint_sha256": hashlib.sha256(endpoint.encode()).hexdigest(),
            "input_sha256": inputs.hexdigest(), "system_prompt": request_prompt(prompt, options["response_format"]),
            "schema": response_schema() if options["response_format"] == "schema" else None}


def run_batch(client, pairs, image_root, out, *, endpoint, model, with_description=False,
              workers=4, attempts=3, max_tokens=20000, response_format="schema"):
    if workers < 1 or attempts < 1:
        raise ValueError("workers and attempts must be positive")
    prompt = system_prompt(with_description)
    options = dict(model=model, max_tokens=max_tokens, response_format=response_format)
    manifest = run_manifest(pairs, image_root, endpoint, prompt, with_description, options)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    record_file, run_file = out / "predictions.jsonl", out / "run.json"
    if run_file.exists():
        if json.loads(run_file.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Different run settings or inputs. Choose a new --out directory.")
    elif any(out.iterdir()):
        raise ValueError("Output is not an existing Task 2 run. Choose a fresh --out.")
    else:
        save_json(run_file, manifest)
    # Keep descriptions out of the run's local scoring table.
    write_csv(out / "pairs.csv", PAIR_FIELDS[:-1],
              ({key: p[key] for key in PAIR_FIELDS[:-1]} for p in pairs))
    completed = load_records(record_file, pairs) if record_file.exists() else {}
    pending = [p for p in pairs if p["query_gid"] not in completed]
    print(f"{len(pairs)} pairs | {len(completed)} complete | {len(pending)} pending")
    if not pending:
        return
    failures = []

    def process(pair):
        description = pair["Description"] if with_description else None
        result = infer(client, image_paths(image_root, pair), prompt, attempts, description=description, **options)
        return {"query_gid": pair["query_gid"], "retrieved_gid": pair["retrieved_gid"], **result}

    with record_file.open("a+", encoding="utf-8", newline="\n") as stream:
        # A valid manually supplied last record may have no final newline.
        if completed:
            with record_file.open("rb") as raw:
                raw.seek(-1, 2)
                if raw.read(1) != b"\n":
                    stream.write("\n")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # Check one pending query before dispatching a full batch. Bound the
            # queue so a rejected request or an interrupt cannot drain the dataset.
            i = 0
            while i < len(pending):
                batch = pending[i:i + (1 if i == 0 else workers)]
                jobs = {pool.submit(process, p): p for p in batch}
                stop = False
                for task in as_completed(jobs):
                    i += 1
                    pair = jobs[task]
                    try:
                        row = task.result()
                    except Exception as exc:
                        # Avoid persisting response bodies, secrets or images.
                        status = getattr(exc, "status_code", None)
                        error = {"query_gid": pair["query_gid"], "error": type(exc).__name__,
                                 "status": status}
                        failures.append(error)
                        print(f"Failed query {pair['query_gid']}: {error['error']} ({status})")
                        if status in (400, 401, 403, 404, 422):
                            stop = True
                    else:
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                        stream.flush()
                    if i % 25 == 0 or i == len(pending):
                        print(f"{i}/{len(pending)} attempted | {len(failures)} failed", flush=True)
                if stop:
                    save_json(out / "failures.json", failures)
                    raise RuntimeError("Inference paused. Check HTTP errors in failures.json before retrying.")
    save_json(out / "failures.json", failures)
    if failures:
        raise RuntimeError(f"{len(failures)} queries failed. See {out / 'failures.json'} and resume this run.")
