"""Exercise the request, response, resume and old-result paths without model calls."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from spatial_reasoning.data import check_inputs, image_paths
from spatial_reasoning.model import request_body, request_prompt
from spatial_reasoning.outputs import load_legacy, load_records, long_rows
from spatial_reasoning.protocol import NAMES, parse_response, system_prompt
from spatial_reasoning.runner import run_batch


def fixture():
    return [{"indicator name": name, "indicator score": i % 3,
             "reasoning explanation": "Synthetic evidence", "matching decision": "Yes",
             "total score": -1} for i, name in enumerate(NAMES)]


class VerificationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pair = dict(query_gid="981234", retrieved_gid="881234",
                         VGI_query_image="private, query.jpg", retrieved_image="private, ref.jpg",
                         Description="Houses near a river")
        self.paths = image_paths(self.root, self.pair)
        for path in self.paths:
            path.parent.mkdir(parents=True)
            path.touch()
        self.stub = patch("spatial_reasoning.model.image_uri", return_value="data:image/jpeg;base64,AA==")
        self.stub.start()
        self.addCleanup(self.stub.stop)

    def test_only_aliases_and_opt_in_context(self):
        for use_text in (False, True):
            body = request_body(self.paths, system_prompt(use_text), model="test", max_tokens=100,
                                response_format="schema",
                                description=self.pair["Description"] if use_text else None)
            raw = json.dumps(body)
            for key in ("query_gid", "retrieved_gid", "VGI_query_image", "retrieved_image"):
                self.assertNotIn(self.pair[key], raw)
            self.assertEqual(self.pair["Description"] in raw, use_text)
            content = body["messages"][1]["content"]
            self.assertEqual(len(content), 4)
            for name in ("vgi.jpg", "svi.jpg", "rsi.jpg"):
                self.assertIn(name, content[0]["text"])

    def test_text_request_uses_recorded_prompt(self):
        prompt = system_prompt()
        body = request_body(self.paths, prompt, model="test", max_tokens=100, response_format="text")
        self.assertEqual(body["messages"][0]["content"], request_prompt(prompt, "text"))
        self.assertIn("JSON array", body["messages"][0]["content"])
        self.assertNotIn("response_format", body)

    def test_validates_names_and_recomputes_total(self):
        result = parse_response(json.dumps(fixture()[::-1]))
        self.assertEqual(result["total_score"], 30)
        self.assertEqual([r["name"] for r in result["indicators"]], list(NAMES))
        for fields in ({"indicator name": NAMES[1]}, {"indicator score": True},
                       {"indicator score": 3}, {"matching decision": "No"},
                       {"reasoning explanation": ""}):
            rows = fixture()
            rows[0].update(fields)
            with self.assertRaises(ValueError):
                parse_response(json.dumps(rows))

    def test_missing_context_and_images(self):
        check_inputs([self.pair], self.root, False)
        with self.assertRaises(ValueError):
            check_inputs([dict(self.pair, Description="")], self.root, True)
        self.paths[1].unlink()
        with self.assertRaises(FileNotFoundError):
            check_inputs([self.pair], self.root, False)

    def test_bad_authorization_stops_after_first_pair(self):
        error = RuntimeError("Do not log the response body")
        error.status_code = 401
        pairs = [dict(self.pair, query_gid=str(i)) for i in range(8)]
        out = self.root / "denied"
        with patch("spatial_reasoning.runner.infer", side_effect=error) as request:
            with self.assertRaisesRegex(RuntimeError, "Inference paused"):
                run_batch(None, pairs, self.root, out, model="M", endpoint="local")
        self.assertEqual(request.call_count, 1)
        self.assertNotIn("response body", (out / "failures.json").read_text(encoding="utf-8"))

    def test_resume_and_legacy_roundtrip(self):
        calls = []

        def create(**kwargs):
            calls.append(kwargs)
            msg = SimpleNamespace(content=json.dumps(fixture()))
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        out = self.root / "run"
        args = (client, [self.pair], self.root, out)
        run_batch(*args, model="M", endpoint="local")
        run_batch(*args, model="M", endpoint="local")
        self.assertEqual(len(calls), 1)
        for change in (dict(model="N"), dict(model="M", with_description=True)):
            with self.assertRaises(ValueError):
                run_batch(*args, endpoint="local", **change)
        predictions = list(load_records(out / "predictions.jsonl", [self.pair]).values())
        legacy = out / "old.json"
        legacy.write_text(json.dumps(list(long_rows([self.pair], predictions))), encoding="utf-8")
        self.assertEqual(load_legacy(legacy, [self.pair]), predictions)


if __name__ == "__main__":
    unittest.main()
