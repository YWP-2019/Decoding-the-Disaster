"""Ordinal damage assessment with exact filename alignment."""

from statistics import fmean

from .protocol import INDICATORS, LEVELS, severity


def _validate(records, source):
    if not isinstance(records, dict) or not records:
        raise ValueError(f"Expected a nonempty {source} dictionary keyed by vgi_filename")
    required = set(INDICATORS)
    for filename, scores in records.items():
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError(f"Invalid {source} filename: {filename!r}")
        if not isinstance(scores, dict) or scores.keys() != required:
            raise ValueError(f"{source} for {filename!r} must have exactly the six indicators")
        for name, value in scores.items():
            if type(value) is not int or value not in (0, 1, 2):
                raise ValueError(f"Expected 0, 1 or 2 in {source} for {filename!r}, {name!r}")


def _matrix():
    return [[0] * 3 for _ in range(3)]


def _ordinal(matrix):
    """Rows are references, columns are predictions, both ordered from 0 to 2."""
    rows = [sum(row) for row in matrix]
    cols = [sum(col) for col in zip(*matrix)]
    n = sum(rows)
    diagonal = sum(matrix[i][i] for i in range(3))
    # Common quadratic weight normalization cancels. Expected counts are
    # row totals times column totals divided by n.
    observed = expected = 0
    for i in range(3):
        for j in range(3):
            weight = (i - j) ** 2
            observed += weight * matrix[i][j]
            expected += weight * rows[i] * cols[j]
    return {
        "n": n,
        "agreement": diagonal / n,
        "quadratic_weighted_kappa": 1 - observed * n / expected if expected else None,
    }


def evaluate(predictions, references):
    """Evaluate the annotated images using six ordinal scores per filename.

    References may cover a subset of predictions. Both inputs must contain
    complete and valid score dictionaries. Rate denominators are the number
    of reference images, including images with correctly predicted severity.
    Macro kappa averages only indicators where kappa is defined.
    """
    _validate(predictions, "prediction")
    _validate(references, "reference")
    missing = references.keys() - predictions.keys()
    if missing:
        raise ValueError(f"Missing predictions for {len(missing)} reference images, e.g. {min(missing)!r}")

    n = len(references)
    overall = _matrix()
    pooled = _matrix()
    matrices = {name: _matrix() for name in INDICATORS}
    absolute_error = 0

    for filename, truth in references.items():
        predicted = predictions[filename]
        actual_total, predicted_total = sum(truth.values()), sum(predicted.values())
        absolute_error += abs(actual_total - predicted_total)
        i = LEVELS.index(severity(actual_total))
        j = LEVELS.index(severity(predicted_total))
        overall[i][j] += 1
        for name, table in matrices.items():
            actual, estimate = truth[name], predicted[name]
            table[actual][estimate] += 1
            pooled[actual][estimate] += 1

    under = sum(overall[i][j] for i in range(3) for j in range(i))
    over = sum(overall[i][j] for i in range(3) for j in range(i + 1, 3))
    levels = _ordinal(overall)
    individual = {name: _ordinal(table) for name, table in matrices.items()}
    kappas = [v["quadratic_weighted_kappa"] for v in individual.values()
              if v["quadratic_weighted_kappa"] is not None]
    return {
        "n_predictions": len(predictions),
        "n_evaluated": n,
        "total_score_mae": absolute_error / n,
        "severity": {
            **levels,
            "levels": list(LEVELS),
            "confusion_matrix": overall,
            "accuracy": levels["agreement"],
            "underestimation_count": under,
            "underestimation_rate": under / n,
            "overestimation_count": over,
            "overestimation_rate": over / n,
        },
        "pooled": _ordinal(pooled),
        "macro": {
            "agreement": fmean(v["agreement"] for v in individual.values()),
            "quadratic_weighted_kappa": fmean(kappas) if kappas else None,
            "n_defined_kappas": len(kappas),
        },
        "per_indicator": individual,
    }
