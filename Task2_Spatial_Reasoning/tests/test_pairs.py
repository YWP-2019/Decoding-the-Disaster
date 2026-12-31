"""Check direction, test-set membership and compatibility with original pair files."""

import tempfile
import unittest
from pathlib import Path

from spatial_reasoning.data import PAIR_FIELDS, load_pairs, prepare_pairs, write_csv

class PairTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.file = Path(temp.name) / "pairs.csv"
        self.split = Path(temp.name) / "split.csv"
        self.rankings = Path(temp.name) / "rankings.csv"
        self.split.write_text(
            "gid,split,image_name\n0,train,train.jpg\n" +
            "".join(f"{i},test,scene_{i:02d}.jpg\n" for i in range(1, 5)),
            encoding="utf-8",
        )
        self.rankings.write_text(
            "query_gid,rank,retrieved_gid,score,is_match\n"
            "1,1,1,0.86,1\n1,2,2,0.33,0\n2,1,1,0.75,0\n"
            "2,2,2,0.68,1\n3,1,3,0.87,1\n4,1,2,0.65,0\n",
            encoding="utf-8",
        )
        self.rows = prepare_pairs(self.split, rankings=self.rankings, expected=4)

    def test_rank_one_and_direction(self):
        self.assertEqual([p["query_gid"] for p in self.rows], ["1", "2", "3", "4"])
        self.assertEqual(self.rows[1]["VGI_query_image"], "scene_02.jpg")
        self.assertEqual(self.rows[1]["retrieved_image"], "scene_01.jpg")
        self.assertEqual(self.rows[0]["retrieved_gid"], self.rows[1]["retrieved_gid"])
        self.assertNotIn("is_match", self.rows[0])

    def test_incomplete_duplicate_and_training_candidates(self):
        rankings = self.rankings.read_text(encoding="utf-8")
        for text in (rankings.replace("1,1,1,", "1,2,1,"),
                     rankings + "\n1,1,1,0.99,1\n",
                     rankings.replace("2,1,1,", "2,1,0,")):
            with self.subTest(text=text):
                self.file.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    prepare_pairs(self.split, rankings=self.file, expected=4)

    def test_legacy_sheet_and_optional_text(self):
        self.rows[1]["Description"] = "Flooding, houses in the background"
        write_csv(self.file, PAIR_FIELDS, self.rows)
        self.assertEqual(load_pairs(self.file), self.rows)
        self.assertEqual(prepare_pairs(self.split, legacy_pairs=self.file, expected=4), self.rows)
        self.assertEqual(prepare_pairs(self.split, rankings=self.rankings,
                                       descriptions=self.file, expected=4), self.rows)

    def test_blank_trailing_description_in_excel(self):
        from openpyxl import Workbook

        path = self.file.with_suffix(".xlsx")
        book = Workbook(write_only=True)
        sheet = book.create_sheet()
        sheet.append(["VGI_query_image", "retrieved_image", "Description"])
        for row in self.rows:
            sheet.append([row["VGI_query_image"], row["retrieved_image"], None])
        book.save(path)
        self.assertEqual(prepare_pairs(self.split, legacy_pairs=path, expected=4), self.rows)

    def test_basename_required(self):
        self.rows[0]["VGI_query_image"] = "../image.jpg"
        write_csv(self.file, PAIR_FIELDS, self.rows)
        with self.assertRaises(ValueError):
            load_pairs(self.file)


if __name__ == "__main__":
    unittest.main()
