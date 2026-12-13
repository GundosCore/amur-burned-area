import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from burn_mask import NO_ESTIMATE, mask_fingerprint
from rf_experiment import (FEATURES, MIN_CONTRAST_GAIN, check_event, dnbr_rule, evaluate_mask,
                           evaluation_area, features, group_windows, predict_rf, scores, split_of)


def layers(nbr_before_inside, nbr_after_inside, nbr_outside=(0.0, 0.35), valid_inside=True):
    """Окно 10 × 10: контур — левая половина, фон — правая. NBR задаётся через B8A/B12."""
    own = np.zeros((10, 10), bool)
    own[:, :5] = True
    data = {}
    for side, inside, outside in (("before", nbr_before_inside, nbr_outside[0]),
                                  ("after", nbr_after_inside, nbr_outside[1])):
        value = np.where(own, inside, outside)
        data[f"{side}_B8A"] = (1 + value) / 2   # NBR = B8A − B12 при B8A + B12 = 1
        data[f"{side}_B12"] = (1 - value) / 2
    valid = np.ones((10, 10), bool)
    if not valid_inside:
        valid[:, :4] = False
    return {"data": data, "own": own, "screening": ~own, "valid": valid}


class EventCheckTest(unittest.TestCase):
    def test_fire_between_dates_passes(self):
        result = check_event(layers(-0.05, -0.05))
        self.assertEqual(result["check"], "прошло")
        self.assertAlmostEqual(result["contrast_after"] - result["contrast_before"], 0.35)

    def test_burned_before_first_date_excluded(self):
        self.assertIn("уже 5 мая", check_event(layers(-0.3, -0.3, (0.0, 0.0)))["check"])

    def test_no_change_excluded(self):
        result = check_event(layers(0.0, 0.3))
        self.assertIn(f"< {MIN_CONTRAST_GAIN}", result["check"])

    def test_cloudy_contour_excluded(self):
        self.assertIn("пригодно", check_event(layers(-0.05, -0.05, valid_inside=False))["check"])


class SplitTest(unittest.TestCase):
    def test_background_requires_full_radius_at_every_edge(self):
        from rf_experiment import background_masks
        burns = np.zeros((90, 90), dtype=bool)
        burns[45, 45] = True
        local, safe = background_masks(burns)
        for pixel in ((14, 45), (75, 45), (45, 14), (45, 75)):
            self.assertTrue(local[pixel])
            self.assertFalse(safe[pixel])
        self.assertTrue(safe[15, 45])
        self.assertTrue(safe[45, 60])  # ровно 300 м до гари
        self.assertFalse(safe[45, 59])

    def test_window_narrower_than_two_margins_has_no_background(self):
        from rf_experiment import background_masks
        burns = np.zeros((30, 80), dtype=bool)
        burns[15, 10] = True
        local, safe = background_masks(burns)
        self.assertTrue(local.any())
        self.assertFalse(safe.any())

    def test_published_split_and_protection_against_leakage(self):
        from rf_experiment import TEST_ID, load_events, read_split, validate_split
        events, _ = load_events()
        rows = read_split()
        validate_split(rows, events)
        test = next(row for row in rows if row["event_id"] == TEST_ID)
        train = next(row for row in rows if row["split"] == "train")
        for row, field, invalid in [(test, "split", "train"), (train, "split", "validation"),
                                    (train, "before_date", "20200505"),
                                    (train, "window_utm", test["window_utm"])]:
            changed = [{**entry, field: invalid} if entry is row else entry for entry in rows]
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_split(changed, events)
        with self.assertRaises(ValueError):
            validate_split(rows + [train], events)

    def test_overlapping_windows_share_group(self):
        groups = group_windows({"A": (0, 0, 10, 10), "B": (5, 5, 15, 15), "C": (20, 20, 30, 30),
                                "D": (14, 14, 21, 21)})
        self.assertEqual(groups, {"A": ["A", "B", "C", "D"]})
        groups = group_windows({"A": (0, 0, 10, 10), "B": (10, 0, 20, 10), "C": (30, 0, 40, 10)})
        self.assertEqual(sorted(groups), ["A", "B", "C"])   # касание по краю — не пересечение

    def test_largest_group_goes_to_train(self):
        from rf_experiment import assign_splits
        groups = {"A": ["A", "B"], "C": ["C"], "D": ["D"]}
        areas = {"A": 500, "B": 600, "C": 900, "D": 100}
        self.assertEqual(assign_splits(groups, areas, "largest_train"),
                         {"A": "train", "C": "validation", "D": "validation"})
        with self.assertRaises(ValueError):
            assign_splits(groups, areas, "по результатам")

    def test_split_is_deterministic(self):
        self.assertEqual(split_of("GP2020-1"), split_of("GP2020-1"))
        self.assertEqual({split_of(f"GP2020-{i}") for i in range(30)}, {"train", "validation"})


class ValidationExampleTest(unittest.TestCase):
    def test_only_rf_false_alarms_on_visible_background(self):
        from validation_examples import select_point
        x = np.zeros((3, len(FEATURES)))
        x[1, FEATURES.index("dNBR")] = 0.2
        sample = {"y": np.array([1, 0, 0]), "surface": np.full(3, 3), "X": x,
                  "xy": np.array([[310, 310], [310, 310], [310, 310]])}
        layers = {"valid": np.ones((31, 31), bool), "far": np.ones((31, 31), bool),
                  "transform": from_origin(0, 620, 20, 20)}
        i, region = select_point(sample, np.ones(3), layers)
        self.assertEqual(i, 2)
        self.assertEqual(layers["valid"][region].shape, (31, 31))
        layers["valid"][0, 0] = False
        with self.assertRaises(ValueError):
            select_point(sample, np.ones(3), layers)


class FeatureTest(unittest.TestCase):
    def test_false_positive_panel_checks_center_and_shows_overlap(self):
        from unittest.mock import Mock
        from validation_examples import prediction_panel
        shape = (31, 31)
        reference = np.zeros(shape, bool)
        reference[0, :2] = True
        data = {f"{side}_{band}": np.ones(shape) for side in ("before", "after")
                for band in ("B04", "B8A", "B12")}
        layers = {"data": data, "any_burn": reference}
        model = Mock()
        prediction = np.zeros(shape, np.uint8)
        prediction[15, 15] = prediction[0, 0] = 1
        model.predict.return_value = prediction.ravel()
        html = prediction_panel(model, layers, np.s_[:, :])
        self.assertEqual(html.count("<i "), 961)
        for color in ("#db571e", "#147f91", "#543773"):
            self.assertEqual(html.count(color), 1)
        reference[15, 15] = True
        with self.assertRaises(ValueError):
            prediction_panel(model, layers, np.s_[:, :])

    def test_features_order_and_values(self):
        before = {"B04": [0.05], "B8A": [0.30], "B12": [0.12]}
        after = {"B04": [0.08], "B8A": [0.14], "B12": [0.20]}
        X = features(before, after)
        self.assertEqual(X.shape, (1, len(FEATURES)))
        row = dict(zip(FEATURES, X[0]))
        self.assertAlmostEqual(row["NBR_before"], 0.18 / 0.42, places=5)
        self.assertAlmostEqual(row["dNBR"], 0.18 / 0.42 + 0.06 / 0.34, places=5)
        self.assertAlmostEqual(row["NDVI_before"], 0.25 / 0.35, places=5)
        self.assertAlmostEqual(row["dB12"], -0.08, places=5)
        self.assertEqual(dnbr_rule(X).tolist(), [1])

    def test_scores(self):
        self.assertEqual(scores(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0])),
                         {"tp": 1, "fp": 1, "fn": 1, "precision": 0.5, "recall": 0.5, "iou": 0.3333, "dice": 0.5})
        self.assertIsNone(scores(np.array([0]), np.array([0]))["precision"])


class AlwaysBurned:
    def predict(self, X):
        return (X[:, FEATURES.index("dNBR")] > -10).astype("uint8")


class PredictionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        transform = from_origin(582200, 5486480, 20, 20)
        profile = dict(driver="GTiff", width=4, height=3, crs="EPSG:32652", transform=transform)
        for side in ("before", "after"):
            (self.data / side).mkdir()
            for band in ("B8A", "B12"):
                with rasterio.open(self.data / side / f"{band}.tif", "w", count=1, dtype="float32",
                                   **profile) as dst:
                    dst.write(np.full((3, 4), 0.2, "float32"), 1)
            with rasterio.open(self.data / side / "RGB.tif", "w", count=3, dtype="float32", **profile) as dst:
                values = np.full((3, 3, 4), 0.05, "float32")
                values[0, 0, 0] = np.nan
                dst.write(values)
        valid = np.ones((3, 4), "uint8")
        valid[2, 3] = 0
        with rasterio.open(self.data / "valid.tif", "w", count=1, dtype="uint8", **profile) as dst:
            dst.write(valid, 1)

    def test_rf_mask_codes_and_grid(self):
        out = self.data / "mask_rf.tif"
        stats = predict_rf(AlwaysBurned(), self.data, out, rows_per_chunk=2)
        with rasterio.open(out) as res, rasterio.open(self.data / "valid.tif") as ref:
            codes = res.read(1)
            self.assertEqual((res.crs, res.transform, res.shape, res.nodata),
                             (ref.crs, ref.transform, ref.shape, NO_ESTIMATE))
        self.assertEqual((codes[0, 0], codes[2, 3], codes[1, 1]), (NO_ESTIMATE, NO_ESTIMATE, 1))
        self.assertEqual(stats["burned_pixels"], 10)
        again = self.data / "again.tif"
        predict_rf(AlwaysBurned(), self.data, again, rows_per_chunk=3)
        self.assertEqual(mask_fingerprint(out), mask_fingerprint(again))

    def test_refuses_to_overwrite_inputs(self):
        with self.assertRaises(ValueError):
            predict_rf(AlwaysBurned(), self.data, self.data / "valid.tif")

    def test_same_evaluation_area(self):
        out = self.data / "mask_rf.tif"
        predict_rf(AlwaysBurned(), self.data, out)
        reference = self.data / "fire.geojson"
        # Контур покрывает два левых столбца (координаты в градусах получаем обратным переводом).
        from rasterio.warp import transform_geom
        square = {"type": "Polygon", "coordinates": [[(582200, 5486480), (582240, 5486480),
                                                      (582240, 5486420), (582200, 5486420),
                                                      (582200, 5486480)]]}
        reference.write_text(json.dumps(transform_geom("EPSG:32652", "EPSG:4326", square)))
        background = self.data / "rois.geojson"
        background.write_text(json.dumps({"features": [
            {"properties": {"bounds_0based_half_open_rc": [0, 3, 2, 4]}}]}))
        labels = evaluation_area(self.data, reference, background)
        self.assertEqual(int((labels == 1).sum()), 6)
        self.assertEqual(int((labels == 0).sum()), 2)
        with self.assertRaisesRegex(ValueError, "без прогноза"):
            evaluate_mask(out, labels)      # пиксель (0, 0) без прогноза попал в область оценки
        labels[0, 0] = NO_ESTIMATE
        result = evaluate_mask(out, labels)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (5, 2, 0))


if __name__ == "__main__":
    unittest.main()
