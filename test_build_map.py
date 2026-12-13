import base64
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from build_map import build, measure


class AreaTest(unittest.TestCase):
    def test_denominator_excludes_unknown_pixels(self):
        codes = np.array([1, 0, 1, 255, 255])
        stats = measure(codes, np.array([True, True, True, True, False]), 0.04)
        self.assertEqual(stats["burned_ha"], 0.08)
        self.assertEqual(stats["evaluated_ha"], 0.12)
        self.assertEqual(stats["valid_pixels"], 4)
        self.assertAlmostEqual(stats["burned_pct_of_evaluated"], 66.6667)

    def test_bad_codes_outside_mask_and_empty_prediction(self):
        for codes in ([2, 255], [0, 1], [255, 255]):
            with self.subTest(codes=codes), self.assertRaises(ValueError):
                measure(np.array(codes), np.array([True, False]), 0.04)


class OfflineMapTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.prediction = self.data / "mask.tif"
        self.output = self.data / "map.html"
        self.transform = from_origin(510000, 5500000, 20, 20)
        dates = {"before": "20200505", "after": "20200522"}
        pair = {
            "event_id": "test", "sensor": "test", "imagery_source": {"credit": "test"},
            "folders": dates, "scenes": {day: {"stac_id": day} for day in dates.values()},
            "width": 2, "height": 2, "epsg": 32652, "affine_row_major": list(self.transform)[:6],
        }
        (self.data / "pair.json").write_text(json.dumps(pair), encoding="utf-8")
        for phase in dates:
            folder = self.data / phase
            folder.mkdir()
            for band in ("B8A", "B12", "RGB"):
                channels = 3 if band == "RGB" else 1
                self.write(folder / f"{band}.tif", np.full((channels, 2, 2), 0.1, dtype="float32"))
        self.write(self.data / "valid.tif", np.array([[[1, 1], [1, 0]]], dtype="uint8"))
        self.write(self.prediction, np.array([[[0, 1], [0, 255]]], dtype="uint8"), nodata=255)

    def write(self, path, values, nodata=None):
        with rasterio.open(path, "w", driver="GTiff", width=2, height=2, count=len(values),
                           crs="EPSG:32652", transform=self.transform,
                           dtype=values.dtype, nodata=nodata) as dst:
            dst.write(values)

    def test_export_matches_geotiff(self):
        build(self.data, self.output, self.prediction)
        html = self.output.read_text(encoding="utf-8")
        payload, _ = json.JSONDecoder().raw_decode(html.split("const data = ", 1)[1])
        self.assertEqual(payload["report"]["burned_ha"], 0.04)
        self.assertEqual(base64.b64decode(payload["tiff"]), self.prediction.read_bytes())
        self.assertEqual(base64.b64decode(payload["codes"]), bytes([0, 1, 0, 255]))
        for phase in ("before", "after"):
            self.assertTrue(base64.b64decode(payload[phase]).startswith(b"\x89PNG"))

    def test_shifted_rgb_preserves_previous_result(self):
        self.output.write_text("previous", encoding="utf-8")
        with rasterio.open(self.data / "after/RGB.tif", "r+") as src:
            src.transform = from_origin(510020, 5500000, 20, 20)
        with self.assertRaisesRegex(ValueError, "сетка"):
            build(self.data, self.output, self.prediction)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "previous")
