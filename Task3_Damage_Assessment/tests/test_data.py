"""Test selection and metadata alignment using temporary input tables."""

import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

from damage_assessment.data import load_samples


class SampleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.split = self.root / "split.csv"
        self.metadata = self.root / "context.csv"
        self.rows = [("0", "train", "train.jpg"), ("10", "test", "x, y.jpg"), ("002", "test", "b.jpg")]
        self.write_split(self.rows)
        for name in ("b.jpg", "x, y.jpg", "other.jpg"):
            (self.root / name).touch()

    def write_split(self, rows):
        with self.split.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file)
            writer.writerow(("gid", "split", "image_name"))
            writer.writerows(rows)

    def test_numeric_order_and_test_only(self):
        items = load_samples(self.split, self.root, expected=2)
        self.assertEqual([(s.gid, s.path.name) for s in items], [("2", "b.jpg"), ("10", "x, y.jpg")])
        self.assertTrue(all(s.description is None for s in items))

    def test_incomplete_input(self):
        with self.assertRaises(ValueError):
            load_samples(self.split, self.root)
        (self.root / "b.jpg").unlink()
        with self.assertRaises(FileNotFoundError):
            load_samples(self.split, self.root, expected=2)

    def test_invalid_rows(self):
        for row in (("2", "train", "c.jpg"), ("4", "train", "B.jpg"), ("4", "dev", "c.jpg"),
                    ("-1", "test", "c.jpg"), ("4", "train", "../c.jpg"), ("4", "train", "x\\c.jpg")):
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.write_split(self.rows + [row])
                load_samples(self.split, self.root, expected=2)

    def test_description_coverage(self):
        self.metadata.write_text("VGI_query_image,Description\nphotos\\B.JPG,context\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Missing descriptions"):
            load_samples(self.split, self.root, expected=2, metadata=self.metadata)
        items = load_samples(self.split, self.root, expected=2, metadata=self.metadata, allow_missing=True)
        self.assertEqual([item.description for item in items], ["context", ""])

    def test_conflict_and_no_matches(self):
        for body in ("B.JPG,one\nfolder/b.jpg,two\n", "train.jpg,other\n", "b.jpg, \n"):
            self.metadata.write_text("filename,Description\n" + body, encoding="utf-8")
            with self.subTest(body=body), self.assertRaises(ValueError):
                load_samples(self.split, self.root, expected=2, metadata=self.metadata, allow_missing=True)

    @unittest.skipUnless(importlib.util.find_spec("openpyxl"), "Excel support requires openpyxl")
    def test_excel_metadata(self):
        from openpyxl import Workbook

        path = self.metadata.with_suffix(".xlsx")
        book = Workbook()
        book.active.append(["vgi_filename", "Description"])
        book.active.append(["x, y.jpg", "first"])
        book.active.append(["B.jpg", "second"])
        book.save(path)
        book.close()
        items = load_samples(self.split, self.root, expected=2, metadata=path)
        self.assertEqual([item.description for item in items], ["second", "first"])


if __name__ == "__main__":
    unittest.main()
