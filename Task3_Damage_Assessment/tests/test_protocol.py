"""Scoring boundaries, response integrity and optional context."""

import json
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from damage_assessment.model import request_body, extract_usage
from damage_assessment.protocol import INDICATORS, parse_output, severity, system_prompt, validate_rows


def rows():
    return [dict(vgi_filename="vgi.jpg", indicator_name=name, reasoning="Visual evidence",
                 indicator_score=i % 3, total_score=-1, damage_severity_level="unknown")
            for i, name in enumerate(INDICATORS)]


class ProtocolTests(unittest.TestCase):
    def test_every_possible_total_and_boundaries(self):
        self.assertEqual([severity(i) for i in range(13)],
                         ["Minor"] * 4 + ["Moderate"] * 4 + ["Severe"] * 5)
        for invalid in (-1, 13, "4", True, 1.5):
            with self.assertRaises(ValueError):
                severity(invalid)

    def test_field_alignment_recomputed_scores_and_local_identity(self):
        supplied = rows()[::-1]
        actual = validate_rows(supplied, "local.jpg")
        self.assertEqual([r["indicator_name"] for r in actual], list(INDICATORS))
        self.assertEqual([r["indicator_score"] for r in actual], [0, 1, 2] * 2)
        self.assertTrue(all(r["total_score"] == 6 and r["damage_severity_level"] == "Moderate"
                            and r["vgi_filename"] == "local.jpg" for r in actual))

    def test_invalid_records(self):
        for changes in ({"indicator_name": INDICATORS[1]}, {"indicator_name": "other"},
                        {"indicator_score": 3}, {"indicator_score": False},
                        {"indicator_score": -1}, {"indicator_score": 0.5}, {"reasoning": " "}):
            supplied = rows()
            supplied[0].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_rows(supplied, "local.jpg")
        with self.assertRaises(ValueError):
            validate_rows(rows()[:-1], "local.jpg")

    def test_json_fence_and_truncation(self):
        raw = json.dumps(rows())
        self.assertEqual(parse_output("```json\n" + raw + "\n```"), rows())
        with self.assertRaises(ValueError):
            parse_output(raw[:-1])

    @patch("damage_assessment.model.image_uri", return_value="data:image/jpeg;base64,AA==")
    def test_fixed_alias_and_description_opt_in(self, _):
        for use_text in (False, True):
            sample = SimpleNamespace(path="hidden_name.jpg", description="Optional context" if use_text else None)
            body = request_body(sample, system_prompt(use_text), "offline")
            payload = json.dumps(body)
            self.assertNotIn("hidden_name", payload)
            self.assertIn("Filename: vgi.jpg", payload)
            self.assertEqual("Optional context" in payload, use_text)
            self.assertEqual("supporting context" in body["messages"][0]["content"], use_text)
            self.assertEqual(sum(x["type"] == "image_url" for x in body["messages"][1]["content"]), 1)

    def test_usage_fields(self):
        usage = extract_usage({"usage": {"total_tokens": 10, "prompt_tokens_details": {"cached_tokens": 2}}})
        self.assertEqual(usage["total_tokens"], 10)
        self.assertEqual(usage["cached_input_tokens"], 2)
        self.assertIsNone(usage["reasoning_tokens"])


if __name__ == "__main__":
    unittest.main()
