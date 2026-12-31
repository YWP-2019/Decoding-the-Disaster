"""Hand-calculated cases for severity, totals and ordinal indicators."""

import json
import unittest

from damage_assessment.evaluation import evaluate
from damage_assessment.protocol import INDICATORS


def _scores(total):
    return {name: max(0, min(2, total - 2 * i)) for i, name in enumerate(INDICATORS)}


class EvaluationTests(unittest.TestCase):
    def test_severity_matrix_rates_and_subset(self):
        refs = {str(i): _scores(n) for i, n in enumerate([3, 4, 7, 8, 12])}
        preds = {str(i): _scores(n) for i, n in enumerate([4, 3, 7, 6, 12, 0])}
        result = evaluate(preds, dict(reversed(list(refs.items()))))
        self.assertEqual(result["n_predictions"], 6)
        self.assertEqual(result["n_evaluated"], 5)
        self.assertEqual(result["total_score_mae"], 4 / 5)
        levels = result["severity"]
        self.assertEqual(levels["levels"], ["Minor", "Moderate", "Severe"])
        self.assertEqual(levels["confusion_matrix"], [[0, 1, 0], [1, 1, 0], [0, 1, 1]])
        self.assertEqual(levels["accuracy"], 2 / 5)
        self.assertEqual(levels["agreement"], levels["accuracy"])
        self.assertAlmostEqual(levels["quadratic_weighted_kappa"], 0.4)
        self.assertEqual(levels["underestimation_count"], 2)
        self.assertEqual(levels["overestimation_count"], 1)
        self.assertEqual(levels["underestimation_rate"], 2 / 5)
        self.assertEqual(levels["overestimation_rate"], 1 / 5)
        self.assertEqual(result["pooled"]["n"], 30)

    def test_macro_omits_undefined_kappas_and_pool_uses_all_scores(self):
        refs = {str(i): _scores(12) for i in range(3)}
        preds = {str(i): _scores(12) for i in range(3)}
        for i, score in enumerate((0, 2, 1)):
            refs[str(i)][INDICATORS[0]] = i
            preds[str(i)][INDICATORS[0]] = score
        result = evaluate(preds, refs)
        self.assertEqual(result["macro"]["n_defined_kappas"], 1)
        self.assertAlmostEqual(result["macro"]["quadratic_weighted_kappa"], 0.5)
        self.assertAlmostEqual(result["pooled"]["quadratic_weighted_kappa"], 7 / 9)
        self.assertAlmostEqual(result["pooled"]["agreement"], 16 / 18)
        self.assertAlmostEqual(result["macro"]["agreement"], 16 / 18)
        self.assertIsNone(result["per_indicator"][INDICATORS[1]]["quadratic_weighted_kappa"])
        self.assertEqual(result["severity"]["accuracy"], 1.0)
        self.assertAlmostEqual(result["total_score_mae"], 2 / 3)

    def test_two_level_reversals_are_single_directional_errors(self):
        result = evaluate({"a": _scores(0), "b": _scores(12)},
                          {"a": _scores(12), "b": _scores(0)})
        levels = result["severity"]
        self.assertEqual(levels["quadratic_weighted_kappa"], -1)
        self.assertEqual(levels["underestimation_count"], 1)
        self.assertEqual(levels["overestimation_count"], 1)
        self.assertEqual(result["total_score_mae"], 12)

    def test_constant_ratings_yield_null(self):
        records = {"a": _scores(0)}
        result = evaluate(records, records)
        for key in ("macro", "pooled", "severity"):
            self.assertIsNone(result[key]["quadratic_weighted_kappa"])
            self.assertEqual(result[key]["agreement"], 1.0)
        self.assertEqual(result["macro"]["n_defined_kappas"], 0)
        json.dumps(result, allow_nan=False)

    def test_exact_filename_matching(self):
        preds = {"A.jpg": _scores(1)}
        for filename in ("a.jpg", " A.jpg", "A.jpg ", "", "  ", None, 1):
            with self.subTest(filename=filename), self.assertRaises(ValueError):
                evaluate(preds, {filename: _scores(1)})

    def test_invalid_records_on_either_side(self):
        valid = {"a": _scores(3)}
        incomplete = _scores(3)
        incomplete.pop(INDICATORS[0])
        for bad in ({}, [], None, {"a": []}, {"a": incomplete}, {"a": dict(_scores(3), extra=0)}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    evaluate(bad, valid)
                with self.assertRaises(ValueError):
                    evaluate(valid, bad)

    def test_reject_invalid_scores_even_outside_subset(self):
        valid = {"a": _scores(3)}
        for score in (True, False, 1.0, "0", -1, 3, None):
            bad = _scores(3)
            bad[INDICATORS[0]] = score
            with self.subTest(score=score):
                with self.assertRaises(ValueError):
                    evaluate({**valid, "b": bad}, valid)
                with self.assertRaises(ValueError):
                    evaluate(valid, {"a": bad})


if __name__ == "__main__":
    unittest.main()
