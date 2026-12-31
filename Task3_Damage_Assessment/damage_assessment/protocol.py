"""Definition and validation of the six-indicator damage scale."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "protocol"
INDICATORS = tuple((ROOT / "indicators.txt").read_text(encoding="utf-8").splitlines())
if len(INDICATORS) != 6 or len({s.casefold() for s in INDICATORS}) != 6 or not all(INDICATORS):
    raise ValueError("The protocol requires six distinct indicator names.")
NAMES = {s.casefold(): s for s in INDICATORS}
BANDS = (("Minor", 0, 3), ("Moderate", 4, 7), ("Severe", 8, 12))
LEVELS = tuple(band[0] for band in BANDS)
FIELDS = ("vgi_filename", "indicator_name", "reasoning", "indicator_score",
          "total_score", "damage_severity_level")
TOKEN_FIELDS = ("input_tokens", "output_tokens", "total_tokens", "cached_input_tokens",
                "reasoning_tokens")


def severity(total: int) -> str:
    if type(total) is int:
        for label, low, high in BANDS:
            if low <= total <= high:
                return label
    raise ValueError("Expected an integer total in the range 0 through 12.")


def system_prompt(with_description=False):
    template = (ROOT / "assessment.txt").read_text(encoding="utf-8")
    note = (ROOT / "context_note.txt").read_text(encoding="utf-8").strip() if with_description else ""
    return template.format(
        context_note=note + "\n\n" if note else "",
        indicators="\n".join(f"{i}. {name}" for i, name in enumerate(INDICATORS, 1)),
        severity_mapping="\n".join(f"{label}: total score {a}-{b}" for label, a, b in BANDS),
    )


def parse_score(value):
    if isinstance(value, str) and value.strip() in {"0", "1", "2"}:
        return int(value)
    if type(value) is not int or value not in (0, 1, 2):
        raise ValueError("Indicator scores must be 0, 1 or 2.")
    return value


def indicator_name(value):
    name = NAMES.get(str(value).strip().casefold())
    if not name:
        raise ValueError("Unknown damage indicator.")
    return name


def parse_output(text):
    """Allow a JSON code fence or a preceding thinking block, never invent missing fields."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty text response.")
    text = text.rsplit("</think>", 1)[-1].strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].strip().removeprefix("json").strip()
    return json.loads(text)


def validate_rows(rows, filename, usage=None):
    """Use the local image identity and recompute both aggregates from the six scores."""
    if not isinstance(rows, list) or len(rows) != len(INDICATORS):
        raise ValueError("Expected exactly six records.")
    grouped = {}
    for row in rows:
        if not isinstance(row, dict) or not set(FIELDS).issubset(row):
            raise ValueError("Missing required response fields.")
        name = indicator_name(row["indicator_name"])
        if name in grouped:
            raise ValueError("Duplicate damage indicator.")
        reason = row["reasoning"]
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Expected a nonempty explanation for each indicator.")
        grouped[name] = (parse_score(row["indicator_score"]), reason.strip())
    total = sum(score for score, reason in grouped.values())
    tokens = {key: (usage or {}).get(key) for key in TOKEN_FIELDS}
    return [
        {"vgi_filename": filename, "indicator_name": name, "reasoning": grouped[name][1],
         "indicator_score": grouped[name][0], "total_score": total,
         "damage_severity_level": severity(total), **tokens}
        for name in INDICATORS
    ]
