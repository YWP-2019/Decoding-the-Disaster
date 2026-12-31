"""Map Task 1 geolocations to VGI queries and paired SVI/RSI references."""

import csv
from pathlib import Path

PAIR_FIELDS = ("query_gid", "retrieved_gid", "VGI_query_image", "retrieved_image", "Description")


def read_table(path, columns):
    """Read CSV or the active worksheet. Keep IDs and filenames as strings."""
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook
        book = load_workbook(path, read_only=True, data_only=True)
        try:
            values = list(book.active.values)
        finally:
            book.close()
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            values = list(csv.reader(handle))
    else:
        raise ValueError(f"{path}: use .csv or .xlsx")
    if not values:
        raise ValueError(f"{path}: empty table")
    keys = [str(k).strip() if k is not None else "" for k in values[0]]
    if len(set(k for k in keys if k)) != sum(bool(k) for k in keys):
        raise ValueError(f"{path}: duplicate column names")
    missing = set(columns) - set(keys)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    records = []
    for line, values_row in enumerate(values[1:], 2):
        fields = [str(x).strip() if x is not None else "" for x in values_row]
        if not any(fields):
            continue
        # XLSX readers may omit trailing empty cells, including Description.
        if path.suffix.lower() == ".xlsx" and len(fields) < len(keys):
            fields.extend([""] * (len(keys) - len(fields)))
        if len(fields) != len(keys):
            raise ValueError(f"{path}: row {line} has the wrong width. Quote filenames containing commas.")
        records.append(dict(zip(keys, fields)))
    if not records:
        raise ValueError(f"{path}: no data rows")
    return records


def write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def basename(name):
    if not name or name in {".", ".."} or any(c in name for c in ("/", "\\", ":", "\0")):
        raise ValueError(f"Expected an image basename, received {name!r}")
    return name


def gid(raw):
    if not raw.isascii() or not raw.isdigit():
        raise ValueError(f"Invalid group ID {raw!r}")
    return str(int(raw))


def test_images(path):
    rows = read_table(path, ("gid", "split", "image_name"))
    images, seen_ids, seen_names = {}, set(), set()
    for row in rows:
        key, name = gid(row["gid"]), basename(row["image_name"])
        if key in seen_ids or name.casefold() in seen_names:
            raise ValueError(f"Duplicate geolocation or filename at gid {key}")
        seen_ids.add(key)
        seen_names.add(name.casefold())
        if row["split"] == "test":
            images[key] = name
        elif row["split"] != "train":
            raise ValueError(f"Unknown split at gid {key}")
    if not images:
        raise ValueError("The split has no test geolocations")
    return images


def prepare_pairs(split, *, rankings=None, legacy_pairs=None, descriptions=None, expected=1756):
    """Select rank 1 once per test query. Repeated references are allowed."""
    if bool(rankings) == bool(legacy_pairs):
        raise ValueError("Choose one ranking file or one legacy pair table")
    images = test_images(split)
    if len(images) != expected:
        raise ValueError(f"Expected {expected} test geolocations, found {len(images)}")
    by_name = {name: key for key, name in images.items()}
    refs, texts = {}, {}
    if rankings:
        rows = read_table(rankings, ("query_gid", "rank", "retrieved_gid"))
    else:
        rows = read_table(legacy_pairs, ("VGI_query_image", "retrieved_image"))
    for row in rows:
        if rankings:
            if int(row["rank"]) != 1:
                continue
            query, ref = gid(row["query_gid"]), gid(row["retrieved_gid"])
        else:
            query = by_name.get(row["VGI_query_image"])
            ref = by_name.get(row["retrieved_image"])
            if not descriptions:
                texts[query] = row.get("Description", "")
        if query not in images or ref not in images:
            raise ValueError(f"Unknown or non-test query/reference: {query}, {ref}")
        if query in refs:
            raise ValueError(f"Multiple rank-1 candidates for query {query}")
        refs[query] = ref
    missing = images.keys() - refs.keys()
    if missing:
        raise ValueError(f"{len(missing)} test queries have no rank-1 candidate")
    if descriptions:
        for row in read_table(descriptions, ("VGI_query_image", "Description")):
            query = by_name.get(row["VGI_query_image"])
            if query is None:
                continue  # A metadata sheet may also cover the training set.
            if query in texts:
                raise ValueError(f"Duplicate description for query {query}")
            texts[query] = row["Description"]
    return [dict(zip(PAIR_FIELDS, (q, refs[q], images[q], images[refs[q]], texts.get(q, ""))))
            for q in sorted(refs, key=int)]


def load_pairs(path):
    rows = read_table(path, PAIR_FIELDS[:-1])
    image_map, known_files, queries = {}, {}, set()
    for row in rows:
        q = row["query_gid"] = gid(row["query_gid"])
        r = row["retrieved_gid"] = gid(row["retrieved_gid"])
        if q in queries:
            raise ValueError(f"Duplicate query {q}")
        queries.add(q)
        row.setdefault("Description", "")
        for key, column in ((q, "VGI_query_image"), (r, "retrieved_image")):
            name = basename(row[column])
            if image_map.setdefault(key, name) != name or known_files.setdefault(name.casefold(), key) != key:
                raise ValueError(f"Conflicting gid and filename at {key}")
    return rows


def image_paths(root, pair):
    return (root / "VGI" / basename(pair["VGI_query_image"]),
            root / "SVI" / basename(pair["retrieved_image"]),
            root / "RSI" / basename(pair["retrieved_image"]))


def check_inputs(pairs, root, with_description):
    for pair in pairs:
        if with_description and not pair["Description"].strip():
            raise ValueError(f"Missing description for query {pair['query_gid']}")
        for path in image_paths(root, pair):
            if not path.is_file():
                raise FileNotFoundError(path)
