"""Evaluate geolocation matches separately from ordinal spatial evidence."""

from collections import Counter
from statistics import fmean


def _pair_key(row):
    ids = row.get("query_gid"), row.get("retrieved_gid")
    if not all(isinstance(g, str) and g and g == g.strip() for g in ids):
        raise ValueError("Expected nonempty query_gid and retrieved_gid strings")
    return ids


def _index(rows, source):
    by_query = {}
    for row in rows:
        query, _ = _pair_key(row)
        if query in by_query:
            raise ValueError(f"Duplicate {source} for query {query}")
        by_query[query] = row
    return by_query


def _fraction(num, den):
    return num / den if den else None


def _ordinal(observations):
    """Each observation is a (reference, prediction) pair on the fixed 0/1/2 scale."""
    counts = Counter(observations)
    n = sum(counts.values())
    actual, predicted = Counter(), Counter()
    observed = 0
    for (a, p), count in counts.items():
        actual[a] += count
        predicted[p] += count
        observed += count * (a - p) ** 2

    # The common weight denominator (2 - 0)^2 cancels in observed / expected.
    expected = sum((a - p) ** 2 * actual[a] * predicted[p]
                   for a in range(3) for p in range(3))
    return {
        "n": n,
        "agreement": _fraction(sum(counts[i, i] for i in range(3)), n),
        "quadratic_weighted_kappa": 1 - n * observed / expected if expected else None,
    }


def _indicator_observations(predictions, names, references):
    names = tuple(names)
    expected = set(names)
    if not names or len(expected) != len(names):
        raise ValueError("Expected a nonempty list of distinct indicator names")

    truth = {}
    for row in references:
        query, candidate = _pair_key(row)
        if query not in predictions or predictions[query]["retrieved_gid"] != candidate:
            raise ValueError(f"Unrecognized reference pair {(query, candidate)}")
        name, score = row.get("indicator"), row.get("score")
        group = truth.setdefault(query, {})
        if name not in expected or name in group:
            raise ValueError(f"Unexpected or repeated reference indicator {name!r} for {query}")
        if score not in ("0", "1", "2"):
            raise ValueError(f"Invalid reference score for {query}, {name!r}")
        group[name] = int(score)

    if not truth:
        raise ValueError("The supplied reference table is empty")
    values = {name: [] for name in names}
    for query, group in truth.items():
        if group.keys() != expected:
            raise ValueError(f"Incomplete reference indicators for {query}")
        scores = {}
        for row in predictions[query].get("indicators", []):
            name, score = row.get("name"), row.get("score")
            if name not in expected or name in scores:
                raise ValueError(f"Unexpected or repeated predicted indicator {name!r} for {query}")
            if type(score) is not int or score not in (0, 1, 2):
                raise ValueError(f"Invalid predicted score for {query}, {name!r}")
            scores[name] = score
        if scores.keys() != expected:
            raise ValueError(f"Incomplete predicted indicators for {query}")
        for name in names:
            values[name].append((group[name], scores[name]))

    return values


def _score_indicators(predictions, names, references):
    values = _indicator_observations(predictions, names, references)
    items = {name: _ordinal(series) for name, series in values.items()}
    kappas = [v["quadratic_weighted_kappa"] for v in items.values()
              if v["quadratic_weighted_kappa"] is not None]
    return {
        "n_pairs": next(iter(items.values()))["n"],
        "pooled": _ordinal(pair for series in values.values() for pair in series),
        "macro": {
            "agreement": fmean(v["agreement"] for v in items.values()),
            "quadratic_weighted_kappa": fmean(kappas) if kappas else None,
            "n_defined_kappas": len(kappas),
        },
        "per_indicator": items,
    }


def evaluate(pairs, predictions, indicator_names, references=None):
    """Require exactly one decision per pair. Yes is positive.

    Match truth comes from exact equality of the query and retrieved IDs.
    Optional reference scores may cover a subset of pairs, with all indicators
    for each selected pair. Undefined statistics become JSON null. The macro
    kappa averages only indicators with defined kappas.
    """
    targets = _index(pairs, "input pair")
    predicted = _index(predictions, "prediction")
    if not targets:
        raise ValueError("No evaluation pairs")
    if targets.keys() != predicted.keys():
        missing = len(targets.keys() - predicted.keys())
        extra = len(predicted.keys() - targets.keys())
        raise ValueError(f"Prediction coverage mismatch ({missing} missing, {extra} extra)")

    matrix = Counter()
    for query, pair in targets.items():
        row = predicted[query]
        if row["retrieved_gid"] != pair["retrieved_gid"]:
            raise ValueError(f"Prediction for {query} belongs to another candidate")
        if row.get("decision") not in ("Yes", "No"):
            raise ValueError(f"Expected Yes or No for {query}")
        matrix[query == pair["retrieved_gid"], row["decision"] == "Yes"] += 1

    tp, fp = matrix[True, True], matrix[False, True]
    tn, fn = matrix[False, False], matrix[True, False]
    result = {
        "n_pairs": len(targets),
        "n_matches": tp + fn,
        "n_non_matches": tn + fp,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "accuracy": (tp + tn) / len(targets),
        "precision": _fraction(tp, tp + fp),
        "recall": _fraction(tp, tp + fn),
        "f1": _fraction(2 * tp, 2 * tp + fp + fn),
        "specificity": _fraction(tn, tn + fp),
    }
    if references is not None:
        result["indicator_scores"] = _score_indicators(predicted, indicator_names, references)
    return result


def summarize_groups(predictions, references, rubric):
    """Pool score pairs within each rubric group over the referenced subset.

    Call after evaluate() with the same prediction and reference rows.
    Each axis is a different breakdown of the same observations.
    """
    rubric = list(rubric)
    values = _indicator_observations(
        _index(predictions, "prediction"),
        [row["indicator"] for row in rubric],
        references,
    )
    rows = []
    for axis in ("category", "dimension"):
        groups = {}
        for row in rubric:
            groups.setdefault(row[axis], []).append(row["indicator"])
        for name, indicators in groups.items():
            rows.append({
                "group_by": axis,
                "group": name,
                "n_indicators": len(indicators),
                **_ordinal(pair for indicator in indicators for pair in values[indicator]),
            })
    return rows
