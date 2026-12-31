"""Select only the test images and align optional context by VGI basename."""

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Sample:
    gid: str
    path: Path
    description: str | None = None


def read_table(path: Path) -> tuple[list[str], list[list[str]]]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.reader(stream))
    elif path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook

        book = load_workbook(path, read_only=True, data_only=True)
        try:
            rows = list(book.active.values)
        finally:
            book.close()
    else:
        raise ValueError(f"{path}: expected CSV or XLSX")
    if not rows:
        raise ValueError(f"{path}: empty table")
    header = [str(value).strip().casefold() if value is not None else "" for value in rows[0]]
    names = [key for key in header if key]
    if len(names) != len(set(names)):
        raise ValueError(f"{path}: duplicate column names")
    body = []
    for line, row in enumerate(rows[1:], 2):
        values = [str(value).strip() if value is not None else "" for value in row]
        if not any(values):
            continue
        # Streaming XLSX writers may omit empty trailing cells, including token counts.
        if path.suffix.lower() == ".xlsx" and len(values) < len(header):
            values.extend([""] * (len(header) - len(values)))
        if len(values) != len(header):
            raise ValueError(f"{path}: wrong column count on row {line}. Quote filenames containing commas.")
        body.append(values)
    return header, body


def load_descriptions(path: Path) -> dict[str, str]:
    """Accept the filename columns used by the original CSV and Excel metadata."""
    header, rows = read_table(Path(path))
    key = next((k for k in ("vgi_query_image", "vgi_filename", "filename") if k in header), None)
    if key is None or "description" not in header:
        raise ValueError("Metadata requires VGI_query_image, vgi_filename or filename, plus Description")
    name_idx, desc_idx = header.index(key), header.index("description")
    result = {}
    for row in rows:
        name = row[name_idx].replace("\\", "/").rsplit("/", 1)[-1].strip().casefold()
        text = row[desc_idx]
        if not name or not text:
            continue
        if name in result and result[name] != text:
            raise ValueError(f"Conflicting descriptions for {name}")
        result[name] = text
    return result


def test_names(path: Path) -> dict[str, str]:
    header, rows = read_table(path)
    required = ("gid", "split", "image_name")
    if not set(required).issubset(header):
        raise ValueError(f"{path}: expected gid, split and image_name columns")
    indexes = [header.index(key) for key in required]
    seen_ids, seen_names, selected = set(), set(), {}
    for row in rows:
        raw_id, partition, name = (row[i] for i in indexes)
        if not raw_id.isascii() or not raw_id.isdigit():
            raise ValueError(f"Invalid gid {raw_id!r}")
        gid = str(int(raw_id))
        if not name or name in {".", ".."} or any(c in name for c in ("/", "\\", ":", "\0")):
            raise ValueError(f"Expected an image basename for gid {gid}")
        if gid in seen_ids or name.casefold() in seen_names:
            raise ValueError(f"Duplicate gid or image_name at gid {gid}")
        seen_ids.add(gid)
        seen_names.add(name.casefold())
        if partition == "test":
            selected[gid] = name
        elif partition != "train":
            raise ValueError(f"Unexpected split {partition!r} at gid {gid}")
    return selected


def load_samples(
    split: Path,
    image_dir: Path,
    *,
    expected: int = 1756,
    metadata: Path | None = None,
    allow_missing: bool = False,
) -> list[Sample]:
    """Return the complete test set in numeric gid order, independent of retrieval."""
    images = test_names(Path(split))
    if expected <= 0 or len(images) != expected:
        raise ValueError(f"Expected {expected} test images, found {len(images)}")
    image_dir = Path(image_dir)
    if not image_dir.is_dir():
        raise FileNotFoundError(f"VGI directory not found: {image_dir}")
    paths = [(gid, image_dir / images[gid]) for gid in sorted(images, key=int)]
    missing = [path.name for _, path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing test images in {image_dir}, including {missing[:3]}")
    if metadata is None:
        return [Sample(gid, path) for gid, path in paths]

    descriptions = load_descriptions(metadata)
    samples = [Sample(gid, path, descriptions.get(path.name.casefold(), "")) for gid, path in paths]
    count = sum(not item.description for item in samples)
    if count == len(samples):
        raise ValueError("No nonempty descriptions matched the test image basenames")
    if count and not allow_missing:
        raise ValueError(f"Missing descriptions for {count} test images")
    return samples
