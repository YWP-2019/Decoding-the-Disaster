"""Read complete triplets, load the original long JSON and export interpretable tables."""

import json
from pathlib import Path

from .data import write_csv
from .protocol import NAMES, RUBRIC, normalize_rows, validate_record


def save_json(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def load_records(path, pairs):
    """Resume or score only records whose query and reference match the input."""
    path = Path(path)
    candidates = {row["query_gid"]: row["retrieved_gid"] for row in pairs}
    indexed = {}
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                rec = validate_record(json.loads(line))
            except ValueError as exc:
                raise ValueError(f"{path}, line {number}: {exc}") from exc
            key = rec["query_gid"]
            if not isinstance(key, str) or key in indexed or key not in candidates:
                raise ValueError(f"Unknown or duplicate query on line {number}")
            if candidates[key] != rec["retrieved_gid"]:
                raise ValueError(f"Different retrieved candidate for {key}")
            indexed[key] = rec
    return indexed


def load_legacy(path, pairs):
    """Read the original flat JSON list, including the real filenames saved locally."""
    rows = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list):
        raise ValueError("Expected a flat JSON list of original indicator rows")
    lookup = {(p["VGI_query_image"], p["retrieved_image"]): p for p in pairs}
    groups = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected a JSON object for each legacy row")
        key = row.get("VGI filename"), row.get("SVI filename")
        if key not in lookup or row.get("RSI filename") != key[1]:
            raise ValueError(f"Cannot align an original prediction with the current pairs: {key}")
        groups.setdefault(key, []).append(row)
    return [{"query_gid": lookup[key]["query_gid"], "retrieved_gid": lookup[key]["retrieved_gid"],
             **normalize_rows(group)} for key, group in groups.items()]


def long_rows(pairs, predictions):
    lookup = {r["query_gid"]: r for r in predictions}
    for pair in pairs:
        pred = lookup[pair["query_gid"]]
        for item in pred["indicators"]:
            yield {"VGI filename": pair["VGI_query_image"], "SVI filename": pair["retrieved_image"],
                   "RSI filename": pair["retrieved_image"], "indicator name": item["name"],
                   "reasoning explanation": item["explanation"], "indicator score": item["score"],
                   "total score": pred["total_score"], "matching decision": pred["decision"]}


def write_report(out, pairs, predictions, metrics, groups=None):
    """Keep one report per evaluation so subset scores cannot mix across runs."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Report directory is not empty: {out}. Choose a fresh --out.")
    out.mkdir(parents=True, exist_ok=True)
    lookup = {r["query_gid"]: r for r in predictions}
    decisions = []
    for pair in pairs:
        q, r = pair["query_gid"], pair["retrieved_gid"]
        answer = lookup[q]["decision"]
        truth = "Yes" if q == r else "No"
        decisions.append({"query_gid": q, "retrieved_gid": r, "truth": truth, "prediction": answer,
                          "correct": int(answer == truth), "total_score": lookup[q]["total_score"]})
    write_csv(out / "decisions.csv", list(decisions[0]), decisions)
    save_json(out / "matches.json", list(long_rows(pairs, predictions)))
    save_json(out / "metrics.json", metrics)
    if "indicator_scores" in metrics:
        by_name = metrics["indicator_scores"]["per_indicator"]
        table = [{**meta, **by_name[name]} for name, meta in zip(NAMES, RUBRIC)]
        write_csv(out / "indicator_metrics.csv", list(table[0]), table)
    if groups:
        write_csv(out / "group_metrics.csv", list(groups[0]), groups)
