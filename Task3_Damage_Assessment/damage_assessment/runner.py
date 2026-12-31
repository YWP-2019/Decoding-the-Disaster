"""Resumable, bounded inference for one model and one set of test images."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from .model import ALIAS, MAX_SIDE, QUALITY, STOP_STATUSES, USER_PROMPT, infer
from .outputs import read_checkpoint, save_json
from .protocol import system_prompt


def _fingerprint(samples):
    """Hash image bytes and optional text to detect changes even at identical paths."""
    digest = hashlib.sha256()
    for sample in samples:
        image_hash = hashlib.sha256()
        with sample.path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                image_hash.update(chunk)
        entry = [sample.gid, sample.path.name, image_hash.hexdigest(), sample.description]
        digest.update(json.dumps(entry).encode("utf-8"))
    return digest.hexdigest()


def run_batch(client, samples, folder, *, model, endpoint, effort=None, workers=4, attempts=3):
    if any(not s.gid.isascii() or not s.gid.isdigit() for s in samples):
        raise ValueError("Each sample must have a numeric gid.")
    if len({s.gid for s in samples}) != len(samples):
        raise ValueError("Duplicate sample IDs.")
    if not samples or workers < 1 or attempts < 1:
        raise ValueError("Require samples and positive worker and attempt counts.")
    use_text = samples[0].description is not None
    if any((s.description is not None) != use_text for s in samples):
        raise ValueError("Mixed description modes within one run.")
    prompt = system_prompt(use_text)
    manifest = {
        "version": 1, "model": model, "reasoning_effort": effort, "temperature": 0,
        "system_prompt": prompt, "user_prefix": USER_PROMPT, "alias": ALIAS,
        "max_side": MAX_SIDE, "quality": QUALITY, "with_description": use_text,
        "n_with_text": sum(bool(s.description) for s in samples),
        "endpoint_sha256": hashlib.sha256(endpoint.encode("utf-8")).hexdigest(),
        "inputs_sha256": _fingerprint(samples),
        "images": [{"gid": s.gid, "vgi_filename": s.path.name} for s in samples],
    }
    folder.mkdir(parents=True, exist_ok=True)
    record = folder / "run.json"
    if record.exists():
        if json.loads(record.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Model, settings, images or text changed. Use a new output directory.")
    elif any(folder.iterdir()):
        raise ValueError("This folder already contains unrelated files. Use an empty directory.")
    else:
        save_json(record, manifest)

    checkpoints = folder / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    pending = []
    for sample in samples:
        path = checkpoints / f"{sample.gid}.json"
        if path.is_file():
            read_checkpoint(path, sample.path.name)
        else:
            pending.append(sample)
    print(f"Selected {len(samples)} images, {len(pending)} pending")
    failures = []
    if not pending:
        save_json(folder / "failures.json", failures)
        return

    def process(sample):
        rows = infer(client, sample, prompt, model, effort, attempts)
        save_json(checkpoints / f"{sample.gid}.json", rows)

    # Probe one image first. Never enqueue the entire dataset on a bad configuration.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        start = 0
        while start < len(pending):
            group = pending[start:start + (workers if start else 1)]
            jobs = {pool.submit(process, s): s for s in group}
            stop = False
            for job in as_completed(jobs):
                try:
                    job.result()
                except Exception as exc:
                    status = getattr(exc, "status_code", None)
                    error = {"gid": jobs[job].gid, "error": type(exc).__name__, "status": status}
                    failures.append(error)
                    print(f"Failed gid {error['gid']}: {error['error']} ({status})")
                    # A failed first request should be investigated before a full run.
                    if start == 0 or status in STOP_STATUSES or isinstance(exc, PermissionError):
                        stop = True
            start += len(group)
            if stop:
                break
            if start == len(pending) or start % 25 < len(group):
                print(f"{start}/{len(pending)} attempted, {len(failures)} failed", flush=True)
    save_json(folder / "failures.json", failures)
    if failures:
        raise RuntimeError("Incomplete run. Check failures.json, resolve the issue and resume.")
