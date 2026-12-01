import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from score_masks import FIELDS, score


class MaskScoringTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.folder = Path(self.temp_dir.name)
        self.rows = []

    def add_pair(self, patient, slice_id, pred, ref):
        paths = []
        for kind, pixels in (("pred", pred), ("ref", ref)):
            path = self.folder / f"{patient}-{slice_id}-{kind}.png"
            image = Image.new("L", (len(pixels), 1))
            image.putdata(pixels)
            image.save(path)
            paths.append(path.name)
        self.rows.append([patient, slice_id, *paths])

    def evaluate(self):
        manifest = self.folder / "pairs.csv"
        with manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            writer.writerows(self.rows)
        return score(manifest)

    def test_patient_pooling_and_empty_masks(self):
        self.add_pair("a", "1", [255, 255, 0], [1, 0, 1])
        self.add_pair("a", "2", [0, 1, 0], [0, 0, 0])
        self.add_pair("b", "1", [0], [1])
        self.add_pair("c", "1", [0], [0])
        self.add_pair("d", "1", [1], [0])
        out = self.evaluate()
        self.assertEqual(out["patients"], 4)
        self.assertEqual(out["slices"], 5)
        self.assertAlmostEqual(out["by_patient"]["a"]["dice"], 2 / 5)
        self.assertAlmostEqual(out["mean_dice_on_reference_positive_patients"], 1 / 5)
        self.assertIsNone(out["by_patient"]["c"]["dice"])
        self.assertEqual(out["by_patient"]["d"]["dice"], 0)
        self.assertEqual(out["reference_negative_patients"], 2)
        self.assertEqual(out["reference_negative_patients_with_any_prediction"], 1)

    def test_perfect_overlap(self):
        self.add_pair("a", "1", [0, 255], [0, 1])
        self.assertEqual(self.evaluate()["mean_dice_on_reference_positive_patients"], 1)

    def test_all_empty_has_no_dice_summary(self):
        self.add_pair("a", "1", [0], [0])
        self.assertIsNone(self.evaluate()["mean_dice_on_reference_positive_patients"])

    def test_shape_mismatch(self):
        self.add_pair("a", "1", [0], [0, 1])
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            self.evaluate()

    def test_continuous_heatmap_rejected(self):
        self.add_pair("a", "1", [0, 64], [0, 1])
        with self.assertRaisesRegex(ValueError, "foreground"):
            self.evaluate()

    def test_repeated_reference_under_another_id_rejected(self):
        self.add_pair("a", "1", [0], [1])
        self.rows.append(["b", "1", *self.rows[0][2:]])
        with self.assertRaisesRegex(ValueError, "repeated"):
            self.evaluate()

    def test_identical_input_path_rejected(self):
        self.add_pair("a", "1", [0], [1])
        self.rows[0][2] = self.rows[0][3]
        with self.assertRaisesRegex(ValueError, "same file"):
            self.evaluate()


if __name__ == "__main__":
    unittest.main()
