"""Тесты CatBoost на синтетических данных: реальные снимки не нужны."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from model import boosting  # noqa: E402
import rf_experiment as rf  # noqa: E402
from burn_mask import mask_fingerprint  # noqa: E402

HAS_CATBOOST = importlib.util.find_spec("catboost") is not None


def synthetic_samples(n=400, seed=0):
    """Гарь: B8A после падает, B12 растёт. Фон: почти без изменений."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.5).astype("uint8")
    before = {"B04": rng.uniform(0.04, 0.08, n), "B8A": rng.uniform(0.25, 0.35, n),
              "B12": rng.uniform(0.15, 0.2, n)}
    after = {"B04": before["B04"] + rng.normal(0, 0.005, n),
             "B8A": before["B8A"] - y * 0.12 + rng.normal(0, 0.01, n),
             "B12": before["B12"] + y * 0.06 + rng.normal(0, 0.01, n)}
    return {"X": rf.features(before, after), "y": y}


def write_pair(root: Path, shape=(6, 6)):
    """Каталог как data/processed: before/after с RGB.tif, B8A.tif, B12.tif и valid.tif."""
    profile = dict(driver="GTiff", width=shape[1], height=shape[0], crs="EPSG:32652",
                   transform=from_origin(582200, 5486480, 20, 20))
    burn = np.zeros(shape, bool)
    burn[1:4, 1:4] = True
    values = {"before": {"B04": 0.06, "B8A": 0.30, "B12": 0.17},
              "after": {"B04": 0.06, "B8A": np.where(burn, 0.18, 0.30), "B12": np.where(burn, 0.23, 0.17)}}
    for side, bands in values.items():
        (root / side).mkdir(parents=True)
        b04 = np.full(shape, bands["B04"], "float32")
        with rasterio.open(root / side / "RGB.tif", "w", count=3, dtype="float32", **profile) as dst:
            dst.write(np.stack([b04, b04, b04]))
        for band in ("B8A", "B12"):
            with rasterio.open(root / side / f"{band}.tif", "w", count=1, dtype="float32", **profile) as dst:
                dst.write(np.broadcast_to(np.asarray(bands[band], "float32"), shape), 1)
    valid = np.ones(shape, "uint8")
    valid[5, :] = 0
    with rasterio.open(root / "valid.tif", "w", count=1, dtype="uint8", **profile) as dst:
        dst.write(valid, 1)
    return valid


class GridTest(unittest.TestCase):
    def test_grid_and_fixed_parameters(self):
        self.assertEqual(boosting.GRID, [{"depth": 4, "iterations": 100}, {"depth": 4, "iterations": 250},
                                         {"depth": 6, "iterations": 100}, {"depth": 6, "iterations": 250}])
        self.assertEqual(boosting.FIXED["random_seed"], 2020)
        self.assertEqual(boosting.FIXED["learning_rate"], 0.1)
        self.assertEqual(boosting.FIXED["task_type"], "CPU")
        self.assertFalse(boosting.FIXED["allow_writing_files"])
        self.assertEqual(boosting.FEATURES, rf.FEATURES)

    def test_tie_selects_simpler_model(self):
        grid = [{"depth": 4, "iterations": 100, "iou": 0.9}, {"depth": 4, "iterations": 250, "iou": 0.9},
                {"depth": 6, "iterations": 100, "iou": 0.8}]
        self.assertEqual(boosting.choose(grid)["iterations"], 100)
        grid[2]["iou"] = 0.95
        self.assertEqual(boosting.choose(grid)["depth"], 6)

    def test_scores_add_true_negatives(self):
        pred, truth = np.array([1, 1, 0, 0, 0]), np.array([1, 0, 1, 0, 0])
        result = boosting.scores(pred, truth)
        self.assertEqual((result["tp"], result["tn"], result["fp"], result["fn"]), (1, 2, 1, 1))
        self.assertEqual(result["iou"], round(1 / 3, 4))
        self.assertEqual(result["dice"], 0.5)


@unittest.skipUnless(HAS_CATBOOST, "catboost не установлен: pip install -r model/requirements-boost.txt")
class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = synthetic_samples(seed=1)
        cls.model = boosting.fit(cls.train, {"depth": 4, "iterations": 100})

    def test_rejects_wrong_input(self):
        X = self.train["X"]
        with self.assertRaises(ValueError):
            boosting.predict(self.model, X.astype("float64"))
        with self.assertRaises(ValueError):
            boosting.predict(self.model, X[:, :14])

    def test_cbm_round_trip_and_labels(self):
        test = synthetic_samples(seed=2)
        labels = boosting.predict(self.model, test["X"])
        self.assertEqual(labels.dtype, np.uint8)
        self.assertTrue(set(np.unique(labels)) <= {0, 1})
        self.assertGreater(boosting.scores(labels, test["y"])["iou"], 0.9)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "catboost.cbm"
            boosting.save(self.model, path)
            copy = boosting.load(path)
            self.assertEqual(list(copy.feature_names_), list(rf.FEATURES))
            np.testing.assert_array_equal(boosting.predict(copy, test["X"]), labels)

    def test_same_seed_same_predictions(self):
        again = boosting.fit(self.train, {"depth": 4, "iterations": 100})
        X = synthetic_samples(seed=3)["X"]
        np.testing.assert_array_equal(again.predict_proba(X), self.model.predict_proba(X))

    def test_mask_codes_grid_and_loaded_copy(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            valid = write_pair(root)
            out = root / "mask_catboost.tif"
            stats = rf.predict_rf(boosting.Codes(self.model), root, out)
            with rasterio.open(out) as src, rasterio.open(root / "valid.tif") as ref:
                codes = src.read(1)
                self.assertEqual((src.crs, src.transform, src.shape), (ref.crs, ref.transform, ref.shape))
                self.assertEqual(src.nodata, 255)
            self.assertTrue(set(np.unique(codes)) <= {0, 1, 255})
            self.assertTrue(np.all(codes[valid == 0] == 255))
            self.assertTrue(np.all(codes[1:4, 1:4] == 1))
            self.assertEqual(codes[0, 5], 0)
            self.assertEqual(stats["burned_pixels"], 9)
            boosting.save(self.model, root / "catboost.cbm")
            copy_out = root / "mask_copy.tif"
            rf.predict_rf(boosting.Codes(boosting.load(root / "catboost.cbm")), root, copy_out)
            self.assertEqual(mask_fingerprint(copy_out), mask_fingerprint(out))


if __name__ == "__main__":
    unittest.main()
