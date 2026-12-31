"""Single source of truth for the indicator taxonomy, prompts and score checks."""

import json
from collections import Counter
from pathlib import Path

from .data import read_table

ROOT = Path(__file__).resolve().parents[1] / "protocol"
RUBRIC = read_table(ROOT / "indicators.csv", ("category", "dimension", "indicator"))
NAMES = tuple(item["indicator"] for item in RUBRIC)
DIMENSIONS = ("Appearance", "Spatial Layout", "Landmark Cue")
CATEGORIES = tuple(dict.fromkeys(r["category"] for r in RUBRIC))
if (len(CATEGORIES) != 5 or len(set(NAMES)) != 30 or "" in NAMES
        or Counter((r["category"], r["dimension"]) for r in RUBRIC)
        != Counter({(c, d): 2 for c in CATEGORIES for d in DIMENSIONS})):
    raise ValueError("Expected five categories with two distinct indicators in each of three dimensions")

ALIASES = {"VGI filename": "vgi.jpg", "SVI filename": "svi.jpg", "RSI filename": "rsi.jpg"}


def system_prompt(with_description=False):
    sections = []
    for category in CATEGORIES:
        lines = [f"Class: {category}"]
        for dimension in DIMENSIONS:
            lines.append(dimension)
            lines.extend("• " + r["indicator"] for r in RUBRIC
                         if r["category"] == category and r["dimension"] == dimension)
        sections.append("\n".join(lines))
    note = (ROOT / "context_note.txt").read_text(encoding="utf-8").strip() if with_description else ""
    template = (ROOT / "verification.txt").read_text(encoding="utf-8")
    # Preserve the original system message, including its surrounding line breaks.
    return "\n" + template.format(context_note=("\n" + note if note else ""), rubric="\n\n".join(sections))


def response_schema():
    properties = {key: {"type": "string"} for key in ALIASES}
    properties.update({
        "indicator name": {"type": "string", "enum": list(NAMES)},
        "reasoning explanation": {"type": "string"},
        "indicator score": {"type": "integer", "enum": [0, 1, 2]},
        "total score": {"type": "integer"},
        "matching decision": {"type": "string", "enum": ["Yes", "No"]},
    })
    return {"type": "array", "minItems": len(NAMES), "maxItems": len(NAMES),
            "items": {"type": "object", "additionalProperties": False,
                      "properties": properties, "required": list(properties)}}


def parse_response(text):
    """Parse only a complete JSON result. Do not guess missing scores or decisions."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty model response")
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = "\n".join(text.splitlines()[1:-1]).strip()
    rows = json.loads(text)
    if isinstance(rows, dict):
        rows = rows.get("indicators")
    return normalize_rows(rows)


def normalize_rows(rows):
    if not isinstance(rows, list) or len(rows) != len(NAMES):
        raise ValueError(f"Expected {len(NAMES)} indicator records")
    by_name, decisions = {}, set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each indicator must be a JSON object")
        name = str(row.get("indicator name", "")).strip()
        explanation = row.get("reasoning explanation")
        score = row.get("indicator score")
        decision = row.get("matching decision")
        if name not in NAMES or name in by_name:
            raise ValueError(f"Unknown or repeated indicator {name!r}")
        if not isinstance(explanation, str) or not explanation.strip():
            raise ValueError(f"Missing explanation for {name}")
        if isinstance(score, str) and score.strip() in ("0", "1", "2"):
            score = int(score)
        if type(score) is not int or score not in (0, 1, 2):
            raise ValueError(f"Invalid score for {name}")
        if decision not in ("Yes", "No"):
            raise ValueError("Expected a Yes or No decision")
        decisions.add(decision)
        by_name[name] = {"name": name, "score": score, "explanation": explanation.strip()}
    if len(decisions) != 1:
        raise ValueError("Conflicting decisions in one triplet")
    return {"decision": decisions.pop(), "total_score": sum(v["score"] for v in by_name.values()),
            "indicators": [by_name[name] for name in NAMES]}


def validate_record(record):
    """Apply the same checks when resuming a run or scoring saved predictions."""
    if not isinstance(record, dict) or not isinstance(record.get("indicators"), list):
        raise ValueError("Invalid prediction record")
    if not all(isinstance(x, dict) for x in record["indicators"]):
        raise ValueError("Invalid indicator object")
    checked = normalize_rows([{"indicator name": x.get("name"), "indicator score": x.get("score"),
                               "reasoning explanation": x.get("explanation"),
                               "matching decision": record.get("decision")}
                              for x in record["indicators"]])
    if type(record.get("total_score")) is not int or checked["total_score"] != record["total_score"]:
        raise ValueError("Saved total does not match the indicator scores")
    return {"query_gid": record.get("query_gid"), "retrieved_gid": record.get("retrieved_gid"), **checked}
