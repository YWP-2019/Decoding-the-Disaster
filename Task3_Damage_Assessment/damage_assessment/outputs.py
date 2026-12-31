"""Atomic checkpoints, long-format exports, and reference-table readers."""

import csv
import json
from pathlib import Path

from .data import read_table
from .protocol import FIELDS, INDICATORS, TOKEN_FIELDS, indicator_name, parse_score, validate_rows


def save_json(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def read_checkpoint(path, filename):
    """Reject mismatched or incomplete files before marking a query complete."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows or any(
        not isinstance(row, dict) or row.get("vgi_filename") != filename for row in rows
    ):
        raise ValueError(f"Invalid checkpoint: {path}")
    checked = validate_rows(rows, filename, rows[0])
    if checked != rows:
        raise ValueError(f"Inconsistent checkpoint: {path}")
    return checked


def export_excel(rows, output):
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

    book = Workbook(write_only=True)
    sheet = book.create_sheet("results")
    fields = FIELDS + TOKEN_FIELDS
    sheet.append(fields)
    for row in rows:
        cells = []
        for field in fields:
            value = row.get(field)
            if isinstance(value, str):
                value = ILLEGAL_CHARACTERS_RE.sub("", value)
            cell = WriteOnlyCell(sheet, value=value)
            if isinstance(value, str):
                cell.data_type = "s"  # Keep model text and filenames literal in spreadsheets.
            cells.append(cell)
        sheet.append(cells)
    temp = output.with_suffix(".tmp.xlsx")
    book.save(temp)
    temp.replace(output)


def export_run(folder, *, excel=True):
    """Export a complete run in split order. Partial runs remain resumable."""
    manifest = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    files = manifest["images"]
    if not files:
        raise ValueError("No images in the run manifest.")
    rows = []
    for item in files:
        gid, name = item["gid"], item["vgi_filename"]
        if not gid.isascii() or not gid.isdigit():
            raise ValueError("Invalid checkpoint ID")
        rows.extend(read_checkpoint(folder / "checkpoints" / f"{gid}.json", name))
    progress = folder / "progress.jsonl"
    temp = folder / "progress.jsonl.tmp"
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(progress)
    if excel:
        export_excel(rows, folder / "damage_assessment.xlsx")
    print(f"Exported {len(files)} images and {len(rows)} indicator rows to {folder}")


def _records(path):
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8-sig") as stream:
            for i, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}, line {i}: expected one indicator per line")
                yield row
    else:
        header, values = read_table(path)
        for row in values:
            yield dict(zip(header, row))


def load_scores(path):
    """Load evaluation inputs, including original Task 3 Excel/JSONL outputs."""
    path = Path(path)
    scores = {}
    for row in _records(path):
        raw = row.get("vgi_filename")
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"{path}: expected vgi_filename")
        filename = raw.strip()
        name = indicator_name(row.get("indicator_name"))
        group = scores.setdefault(filename, {})
        if name in group:
            raise ValueError(f"{path}: repeated indicator for {filename}: {name}")
        group[name] = parse_score(row.get("indicator_score"))
    if not scores or any(len(row) != len(INDICATORS) for row in scores.values()):
        raise ValueError(f"{path}: expected all six indicators exactly once per image")
    return scores


def write_report(folder, metrics):
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Use an empty report directory to avoid mixing evaluations.")
    folder.mkdir(parents=True, exist_ok=True)
    save_json(folder / "metrics.json", metrics)
    with (folder / "indicator_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["indicator_name", "n", "agreement", "quadratic_weighted_kappa"])
        for name, result in metrics["per_indicator"].items():
            writer.writerow([name, result["n"], result["agreement"], result["quadratic_weighted_kappa"]])
    with (folder / "severity_confusion.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        levels = metrics["severity"]["levels"]
        writer.writerow(["reference_vs_prediction", *levels])
        for level, counts in zip(levels, metrics["severity"]["confusion_matrix"]):
            writer.writerow([level, *counts])
