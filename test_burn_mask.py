import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio

from burn_mask import (BURNED, NO_ESTIMATE, classify, explain, mask_fingerprint, nbr, predict,
                       verify_output)
from make_synthetic_pair import make_pair


class FormulaTest(unittest.TestCase):
    def test_nbr_known_value_and_zero_denominator(self):
        result = nbr([0.3, 0.0, 0.15], [0.12, 0.0, 0.2])
        self.assertAlmostEqual(result[0], 0.18 / 0.42)
        self.assertTrue(np.isnan(result[1]))
        self.assertAlmostEqual(result[2], -0.05 / 0.35)

    def test_classify_codes(self):
        before = (np.array([3000, 3000, 3000, 3000, 3000]), np.array([1200, 1200, 1200, 1200, 1200]))
        after = (np.array([1500, 2700, 0, 1500, 3000]), np.array([2000, 1300, 0, 2000, 1200]))
        valid = np.array([True, True, True, False, True])
        codes, dnbr = classify(before, after, valid)
        self.assertEqual(codes.tolist(), [BURNED, 0, NO_ESTIMATE, NO_ESTIMATE, 0])
        self.assertAlmostEqual(dnbr[0], 18 / 42 + 5 / 35)

    def test_threshold_shift_changes_verdict(self):  # dNBR = 0.0786
        codes, _ = classify((np.array([3000]), np.array([1200])),
                            (np.array([2700]), np.array([1300])), np.array([True]), threshold=0.0786)
        self.assertEqual(codes.tolist(), [0])
        codes, _ = classify((np.array([3000]), np.array([1200])),
                            (np.array([2700]), np.array([1300])), np.array([True]), threshold=0.078)
        self.assertEqual(codes.tolist(), [BURNED])

    def test_offset_moves_reflectance(self):
        codes, _ = classify((np.array([1000]), np.array([1000])), (np.array([1500]), np.array([2000])),
                            np.array([True]), offset=-1000)
        self.assertEqual(codes.tolist(), [NO_ESTIMATE])


class SyntheticPairTest(unittest.TestCase):
    def setUp(self):
        # На Windows MLflow держит файл базы открытым до конца процесса.
        temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        make_pair(self.root)
        self.args = (self.root / "before", self.root / "after", self.root / "valid.tif")

    def test_mask_on_source_grid(self):
        out = self.root / "mask.tif"
        stats = predict(*self.args, out)
        verify_output(out, self.args[2], stats)
        with rasterio.open(out) as res, rasterio.open(self.args[2]) as ref:
            self.assertEqual((res.crs, res.transform, res.shape), (ref.crs, ref.transform, ref.shape))
            codes = res.read(1)
        self.assertEqual(stats["burned_pixels"], 9)
        self.assertEqual(stats["no_estimate_pixels"], 2)
        self.assertAlmostEqual(stats["burned_ha"], 0.36)
        self.assertTrue((codes[1:4, 1:4] == BURNED).all())
        self.assertEqual((codes[4, 4], codes[5, 0], codes[0, 5]), (0, NO_ESTIMATE, NO_ESTIMATE))

    def test_repeat_gives_same_mask(self):
        first, second = self.root / "first.tif", self.root / "second.tif"
        predict(*self.args, first)
        predict(*self.args, second)
        self.assertEqual(mask_fingerprint(first), mask_fingerprint(second))

    def test_explain_pixel(self):
        text = explain(*self.args, row=4, col=4)
        self.assertIn("NBR до = (0.3000 − 0.1200) / (0.3000 + 0.1200)", text)
        self.assertIn("код 0 (фон)", text)
        self.assertIn("знаменатель", explain(*self.args, row=5, col=0))

    def test_rejects_bad_parameters(self):
        out = self.root / "mask.tif"
        for kwargs, message in [({"threshold": float("nan")}, "конечным"),
                                ({"threshold": 5}, r"\[-2, 2\]"),
                                ({"scale": 0}, "больше 0"),
                                ({"offset": float("inf")}, "конечным")]:
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, message):
                predict(*self.args, out, **kwargs)

    def test_refuses_to_overwrite_inputs(self):
        before, after, mask = self.args
        for out in (mask, after / "B8A.tif", before / "new.tif", self.root / "mask.png"):
            with self.subTest(out=out), self.assertRaises(ValueError):
                predict(*self.args, out)
        with rasterio.open(after / "B8A.tif") as src:
            self.assertEqual(src.read(1)[2, 2], 1440)

    def test_threshold_source_follows_threshold(self):
        from burn_mask import THRESHOLD_SOURCE, describe_threshold
        self.assertEqual(describe_threshold(0.1)[0], THRESHOLD_SOURCE)
        self.assertNotIn("FIREMON", describe_threshold(0.2)[0])
        self.assertEqual(describe_threshold(0.2, "подобран на событиях разработки")[0],
                         "подобран на событиях разработки")

    def test_mlflow_replay(self):
        try:
            import mlflow  # noqa: F401
        except ImportError:
            self.skipTest("mlflow не установлен")
        from argparse import Namespace
        from burn_mask import input_hashes, replay, track
        out, db = self.root / "mask.tif", self.root / "mlflow.db"
        stats = predict(*self.args, out)
        args = Namespace(before=self.args[0], after=self.args[1], mask=self.args[2], out=out,
                         threshold=0.1, scale=1e-4, offset=0.0, event="synthetic")
        run_id = track(db, args, stats, input_hashes(*self.args), mask_fingerprint(out))
        same, message = replay(db, run_id, self.root / "replay.tif")
        self.assertTrue(same, message)
        from burn_mask import export_run
        card = export_run(db, run_id, self.root / "card.json")
        self.assertEqual(card["params"]["threshold"], "0.1")
        self.assertIn("prediction/mask.tif", card["artifacts"])
        self.assertIn("FIREMON", card["tags"]["threshold_source"])
        with rasterio.open(self.args[1] / "B12.tif", "r+") as dst:
            dst.write(np.full((6, 6), 1, dtype="uint16"), 1)
        same, message = replay(db, run_id, self.root / "replay2.tif")
        self.assertFalse(same)
        self.assertIn("after_B12", message)


if __name__ == "__main__":
    unittest.main()
