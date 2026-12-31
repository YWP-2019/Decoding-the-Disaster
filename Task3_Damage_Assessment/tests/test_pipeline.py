"""Offline integration checks for checkpoints, API failure handling and exports."""

import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from damage_assessment.data import Sample
from damage_assessment.evaluation import evaluate
from damage_assessment.outputs import export_run, load_scores, write_report
from damage_assessment.protocol import INDICATORS
from damage_assessment.runner import run_batch


def fake_reply(**kwargs):
    rows = [dict(vgi_filename="vgi.jpg", indicator_name=name, indicator_score=1,
                 total_score=6, damage_severity_level="Moderate", reasoning="=literal text")
            for name in INDICATORS]
    msg = SimpleNamespace(content=json.dumps(rows))
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "run"
        self.items = [Sample(str(i), self.root / f"image, {i}.jpg") for i in range(5)]
        for item in self.items:
            item.path.touch()
        stub = patch("damage_assessment.model.image_uri", return_value="data:image/jpeg;base64,AA==")
        stub.start()
        self.addCleanup(stub.stop)
        self.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_reply)))

    def submit(self, **overrides):
        opts = {"model": "offline", "endpoint": "local", "attempts": 1}
        run_batch(self.client, self.items, self.out, **{**opts, **overrides})

    def test_resume_and_run_isolation(self):
        with patch.object(self.client.chat.completions, "create", side_effect=fake_reply) as create:
            self.submit()
            self.submit()
            self.assertEqual(create.call_count, len(self.items))
            with self.assertRaises(ValueError):
                self.submit(model="different")
            self.items[0].path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                self.submit()
            self.assertEqual(create.call_count, len(self.items))

    def test_bad_key_stops_after_first_query_and_is_resumable(self):
        error = RuntimeError("private response")
        error.status_code = 401
        with patch.object(self.client.chat.completions, "create", side_effect=error) as create:
            with self.assertRaises(RuntimeError):
                self.submit()
            self.assertEqual(create.call_count, 1)
        self.assertNotIn("private response", (self.out / "failures.json").read_text())
        with self.assertRaises(FileNotFoundError):
            export_run(self.out, excel=False)
        self.submit()
        export_run(self.out, excel=False)
        self.assertEqual(len(load_scores(self.out / "progress.jsonl")), len(self.items))

    def test_invalid_checkpoint_is_rejected(self):
        self.submit()
        (self.out / "checkpoints/0.json").write_text("[]", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.submit()
        with self.assertRaises(ValueError):
            export_run(self.out, excel=False)

    def test_jsonl_scoring_and_coverage(self):
        self.submit()
        export_run(self.out, excel=False)
        path = self.out / "progress.jsonl"
        scores = load_scores(path)
        self.assertEqual(len(scores), len(self.items))
        reference = {self.items[0].path.name: {n: 0 for n in INDICATORS}}
        report = evaluate(scores, reference)
        self.assertEqual(report["severity"]["overestimation_count"], 1)
        write_report(self.root / "report", report)
        self.assertTrue((self.root / "report/severity_confusion.csv").is_file())
        with path.open("a", encoding="utf-8") as dst:
            dst.write(path.read_text(encoding="utf-8").splitlines()[0] + "\n")
        with self.assertRaises(ValueError):
            load_scores(path)

    @unittest.skipUnless(importlib.util.find_spec("openpyxl"), "Excel tests require openpyxl")
    def test_excel_roundtrip_keeps_strings_literal(self):
        from openpyxl import load_workbook
        self.submit()
        export_run(self.out)
        path = self.out / "damage_assessment.xlsx"
        self.assertEqual(load_scores(path), load_scores(self.out / "progress.jsonl"))
        book = load_workbook(path, read_only=True)
        try:
            self.assertEqual(book.active["C2"].data_type, "s")
            self.assertEqual(book.active["C2"].value, "=literal text")
        finally:
            book.close()


if __name__ == "__main__":
    unittest.main()
