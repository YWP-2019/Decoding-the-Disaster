"""Small, hand-checkable evaluations with no network or model dependency."""

import json
import unittest

from spatial_reasoning.evaluation import evaluate, summarize_groups


NAMES = ("Roads", "Trees")


def prediction(q, r, decision, roads, trees):
    return {
        "query_gid": q,
        "retrieved_gid": r,
        "decision": decision,
        "total_score": roads + trees,
        "indicators": [
            {"name": "Trees", "score": trees, "explanation": "Example"},
            {"name": "Roads", "score": roads, "explanation": "Example"},
        ],
    }


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            prediction("01", "01", "Yes", 0, 2),
            prediction("02", "01", "Yes", 2, 2),
            prediction("03", "03", "No", 1, 2),
            prediction("04", "03", "No", 0, 0),
            prediction("05", "04", "No", 1, 2),
        ]
        self.pairs = [
            {"query_gid": r["query_gid"], "retrieved_gid": r["retrieved_gid"]}
            for r in self.rows
        ]
        self.refs = [
            dict(pair, indicator=name, score=str(score))
            for i, pair in enumerate(self.pairs[:3])
            for name, score in zip(NAMES, (i, 2))
        ]

    def test_binary_all_pairs_no_references(self):
        result = evaluate(self.pairs, self.rows[::-1], NAMES)
        self.assertEqual(result["confusion_matrix"], dict(tp=1, fp=1, tn=2, fn=1))
        self.assertEqual(result["n_matches"], 2)
        self.assertEqual(result["n_non_matches"], 3)
        self.assertEqual(result["accuracy"], 3 / 5)
        self.assertEqual(result["specificity"], 2 / 3)
        for key in ("precision", "recall", "f1"):
            self.assertEqual(result[key], 0.5)
        self.assertNotIn("indicator_scores", result)

    def test_ordinal_subset_and_constant_indicator(self):
        result = evaluate(self.pairs, self.rows, NAMES, self.refs[::-1])
        self.assertEqual(result["n_pairs"], 5)
        scores = result["indicator_scores"]
        self.assertEqual(scores["n_pairs"], 3)
        self.assertEqual(scores["pooled"]["n"], 6)
        self.assertAlmostEqual(scores["pooled"]["agreement"], 4 / 6)
        self.assertAlmostEqual(scores["pooled"]["quadratic_weighted_kappa"], 5 / 7)
        self.assertIsNone(scores["per_indicator"]["Trees"]["quadratic_weighted_kappa"])
        self.assertEqual(scores["per_indicator"]["Roads"]["agreement"], 1 / 3)
        self.assertEqual(scores["macro"]["n_defined_kappas"], 1)
        self.assertEqual(scores["macro"]["quadratic_weighted_kappa"], 0.5)
        json.dumps(result, allow_nan=False)

    def test_rubric_order_and_pooled_subset(self):
        rubric = [
            dict(category="Vegetation", dimension="Appearance", indicator="Trees"),
            dict(category="Roads", dimension="Appearance", indicator="Roads"),
        ]
        rows = summarize_groups(self.rows[::-1], self.refs[::-1], rubric)
        self.assertEqual([(r["group_by"], r["group"]) for r in rows], [
            ("category", "Vegetation"), ("category", "Roads"), ("dimension", "Appearance")
        ])
        self.assertEqual([r["n_indicators"] for r in rows], [1, 1, 2])
        self.assertEqual([r["n"] for r in rows], [3, 3, 6])
        self.assertEqual(rows[0]["agreement"], 1.0)
        self.assertIsNone(rows[0]["quadratic_weighted_kappa"])
        self.assertAlmostEqual(rows[1]["quadratic_weighted_kappa"], 0.5)
        self.assertAlmostEqual(rows[2]["quadratic_weighted_kappa"], 5 / 7)
        self.assertAlmostEqual(rows[2]["agreement"], 4 / 6)

    def test_grouped_scores_require_same_retrieved_location(self):
        rubric = [dict(category="Scene", dimension=name, indicator=name) for name in NAMES]
        refs = [dict(self.refs[0], retrieved_gid="changed")] + self.refs[1:]
        with self.assertRaises(ValueError):
            summarize_groups(self.rows, refs, rubric)

    def test_degenerate_metrics_are_null(self):
        result = evaluate(self.pairs[3:], self.rows[3:], NAMES)
        for key in ("precision", "recall", "f1"):
            self.assertIsNone(result[key])
        rows = [prediction("1", "1", "No", 0, 0)]
        refs = [dict(query_gid="1", retrieved_gid="1", indicator=name, score="0")
                for name in NAMES]
        result = evaluate(rows, rows, NAMES, refs)
        self.assertEqual(result["f1"], 0)
        self.assertIsNone(result["specificity"])
        self.assertIsNone(result["indicator_scores"]["macro"]["quadratic_weighted_kappa"])
        self.assertIsNone(result["indicator_scores"]["pooled"]["quadratic_weighted_kappa"])

    def test_reject_missing_duplicate_unknown_or_changed_pairs(self):
        for bad in (
            self.rows[:-1],
            self.rows + self.rows[:1],
            self.rows + [dict(self.rows[0], query_gid="new")],
            [dict(self.rows[0], retrieved_gid="1")] + self.rows[1:],
            [dict(self.rows[0], decision="Maybe")] + self.rows[1:],
        ):
            with self.assertRaises(ValueError):
                evaluate(self.pairs, bad, NAMES)
        with self.assertRaises(ValueError):
            evaluate(self.pairs + self.pairs[:1], self.rows, NAMES)
        with self.assertRaises(ValueError):
            evaluate([], [], NAMES)

    def test_reject_partial_duplicate_and_invalid_reference_rows(self):
        for bad in ([], self.refs[:-1], self.refs + self.refs[:1]):
            with self.assertRaises(ValueError):
                evaluate(self.pairs, self.rows, NAMES, bad)
        for change in (dict(score="3"), dict(score="1.0"), dict(indicator="Other"),
                       dict(query_gid="1"), dict(retrieved_gid="unknown")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                evaluate(self.pairs, self.rows, NAMES, [dict(self.refs[0], **change)] + self.refs[1:])

    def test_reject_invalid_predicted_indicators(self):
        for change in (dict(score=True), dict(score=3), dict(name="Roads")):
            self.rows[0] = prediction("01", "01", "Yes", 0, 2)
            self.rows[0]["indicators"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                evaluate(self.pairs, self.rows, NAMES, self.refs)


if __name__ == "__main__":
    unittest.main()
