import base64
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_geom

from compare_models import compare, paired_results
from task3 import evaluator


class PairedTest(unittest.TestCase):
    def test_shared_footprint_and_unlabelled_area(self):
        # Последний пиксель без метки влияет только на площадь и расхождения.
        result = paired_results(
            np.array([1, 0, 1, 0, 255, 1, 1]), np.array([0, 1, 0, 0, 1, 255, 0]),
            np.ones(7, dtype=bool), np.array([1, 1, 0, 0, 1, 1, 0], dtype=bool),
            np.array([0, 0, 1, 1, 0, 0, 0], dtype=bool), 0.04)
        self.assertEqual(result["common_pixels"], 5)
        self.assertEqual(result["different_pixels"], 4)
        self.assertEqual(result["dnbr"]["burned_ha"], 0.12)
        self.assertEqual(result["dnbr"]["FP"], 1)
        self.assertAlmostEqual(result["dnbr"]["IoU"], 1 / 3)
        self.assertEqual(result["rf"]["TN"], 2)
        self.assertEqual(result["rf"]["IoU"], 0.5)

    def test_no_class_support_or_overlapping_labels(self):
        ones = np.ones(2, dtype=bool)
        pos = np.array([True, False])
        with self.assertRaisesRegex(ValueError, "обоих классов"):
            paired_results(ones, np.array([1, 255]), ones, pos, ~pos, 0.04)
        with self.assertRaisesRegex(ValueError, "пересекаются"):
            paired_results(ones, ones, ones, pos, ones, 0.04)


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "config.json"
        self.rf = self.root / "rf.tif"
        c = evaluator.read_config(Path(__file__).resolve().parents[2] / "task3/amur.config.json")
        for key in ("valid_mask", "prediction", "burned", "unburned"):
            c[key] = key + (".geojson" if key in ("burned", "unburned") else ".tif")
        self.path.write_text(json.dumps(c), encoding="utf-8")
        for index, key in enumerate(("burned", "unburned")):
            x, y = 510000 + 20 * index, 5500000
            ring = [(x, y), (x+20, y), (x+20, y-20), (x, y-20), (x, y)]
            geom = transform_geom("EPSG:32652", "EPSG:4326",
                                  {"type": "Polygon", "coordinates": [ring]})
            obj = {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": geom}]}
            (self.root / c[key]).write_text(json.dumps(obj), encoding="utf-8")
        self.write(self.root / c["valid_mask"], [1, 1, 1, 0])
        self.base = self.root / c["prediction"]
        self.write(self.base, [1, 0, 1, 255])
        self.review = {"mask_sha256": evaluator.sha(self.base), "event": c["event_id"],
                       "threshold": 0.1, "cases": [{"case": "A", "pixel_rc0": [1, 0]}]}

    def write(self, path, values, shift=0, nodata=255):
        with rasterio.open(path, "w", driver="GTiff", width=2, height=2, count=1,
                           transform=from_origin(510000+shift, 5500000, 20, 20),
                           crs="EPSG:32652", dtype="uint8", nodata=nodata) as dst:
            dst.write(np.array(values, dtype="uint8").reshape(2, 2), 1)

    def test_undefined_precision_and_exact_export(self):
        self.write(self.rf, [0, 0, 255, 255])
        result = compare(self.path, self.rf, self.review)
        report = result["summary"]
        self.assertIsNone(report["paired"]["rf"]["precision"])
        self.assertEqual(report["paired"]["dnbr"]["burned_ha"], 0.04)
        self.assertEqual(report["full_window"]["dnbr"]["burned_ha"], 0.08)
        self.assertEqual(report["cases"]["A"]["rf"], 255)
        self.assertEqual(report["sha256"]["rf"], evaluator.sha(self.rf))
        self.assertEqual(base64.b64decode(result["tiff"]), self.rf.read_bytes())
        json.dumps(result, allow_nan=False)

    def test_reject_incompatible_inputs(self):
        for values, shift, nodata in [([1, 0, 1, 255], 20, 255), ([1, 0, 1, 255], 0, None),
                                      ([1, 2, 0, 255], 0, 255), ([1, 0, 0, 0], 0, 255)]:
            self.write(self.rf, values, shift, nodata)
            with self.subTest(values=values, shift=shift, nodata=nodata), self.assertRaises(ValueError):
                compare(self.path, self.rf, self.review)
        with self.assertRaisesRegex(ValueError, "отдельный"):
            compare(self.path, self.base, self.review)

    def test_changed_baseline(self):
        self.write(self.rf, [0, 0, 255, 255])
        self.write(self.base, [0, 1, 1, 255])
        with self.assertRaisesRegex(ValueError, "отличается"):
            compare(self.path, self.rf, self.review)
