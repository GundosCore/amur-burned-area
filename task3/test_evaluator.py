import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_geom

from evaluator import counts, metric_dict


ENTRY = Path(__file__).with_name("evaluator.py")


def raster(path, values, shift=0):
    a = np.array(values, dtype="uint8")
    with rasterio.open(path, "w", driver="GTiff", crs="EPSG:32652",
                       height=a.shape[0], width=a.shape[1], count=1,
                       transform=from_origin(500000+shift, 5500000, 30, 30),
                       nodata=255, dtype="uint8") as ds:
        ds.write(a, 1)


def box(path, xmin, ymin, xmax, ymax):
    g = {"type": "Polygon", "coordinates": [[(xmin, ymin), (xmax, ymin),
                                              (xmax, ymax), (xmin, ymax), (xmin, ymin)]]}
    g = transform_geom("EPSG:32652", "EPSG:4326", g)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": g}]}), encoding="utf-8")


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.p = Path(self.temp.name)
        raster(self.p / "prediction.tif", [[1, 0, 1, 1], [1, 1, 0, 1], [255, 1, 1, 1]])
        raster(self.p / "valid.tif", [[1, 1, 1, 1], [1, 0, 1, 1], [1, 1, 255, 1]])
        box(self.p / "burned.geojson", 500000, 5499910, 500060, 5500000)
        box(self.p / "unburned.geojson", 500060, 5499910, 500090, 5500000)
        self.c = dict(
            event_id="SYNTHETIC-only", train_event_ids=[], tune_event_ids=[],
            before_date="2020-04-01", event_evidence_from="2020-04-02",
            event_evidence_to="2020-04-03", after_date="2020-04-04",
            prediction="prediction.tif", valid_mask="valid.tif", burned="burned.geojson",
            unburned="unburned.geojson", pred_burned_code=1, pred_unburned_code=0, valid_codes=[1],
            reference_evidence="Synthetic burned test polygons.",
            unburned_evidence="Synthetic label; no real inference.",
            validity_definition="1=synthetic valid, 0=excluded, 255=nodata",
            frozen_parameters={"method": "test fixture"},
            ids={k: f"synthetic-{k}" for k in (
                "before", "after", "prediction", "valid_mask", "burned", "unburned")})
    def cli(self, out="out"):
        (self.p / "config.json").write_text(json.dumps(self.c), encoding="utf-8")
        return subprocess.run([sys.executable, str(ENTRY), str(self.p / "config.json"),
                               "--out", str(self.p / out)], text=True,
                              capture_output=True, check=False, env=os.environ.copy())

    def test_wrong_prediction_identity(self):
        self.c["prediction_pixels_sha256"] = "0" * 64
        result = self.cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("prediction pixels differ", result.stderr)

    def test_manual_counts(self):
        p, b, use = map(lambda x: np.array(x, dtype=bool),
                        ([1, 0, 1, 1], [1, 1, 0, 0], [1, 1, 1, 0]))
        self.assertEqual(counts(p, b, use), (1, 1, 1))
        self.assertEqual(metric_dict(1, 1, 1), dict(TP=1, FP=1, FN=1,
            precision=0.5, recall=0.5, IoU=1/3, Dice=0.5))
        self.assertEqual(metric_dict(0, 0, 0), dict(TP=0, FP=0, FN=0,
            precision=None, recall=None, IoU=None, Dice=None))

    def test_cli_geotiff_metrics_and_exact_rerun(self):
        for out in ("run1", "run2"):
            run = self.cli(out)
            self.assertEqual(run.returncode, 0, run.stderr)
        a, b = self.p / "run1", self.p / "run2"
        for name in ("metrics.json", "disagreement.tif"):
            self.assertEqual((a / name).read_bytes(), (b / name).read_bytes())
        report = json.loads((a / "metrics.json").read_text())
        self.assertEqual(report["metrics"], dict(TP=3, FP=1, FN=1, precision=.75, recall=.75, IoU=.60, Dice=.75))
        self.assertEqual(report["evaluation"]["pixels"], 6)
        self.assertAlmostEqual(report["evaluation"]["area_ha"], 0.54)
        with rasterio.open(a / "disagreement.tif") as ds:
            self.assertEqual(ds.crs.to_string(), "EPSG:32652")
            self.assertEqual(ds.nodata, 255)
            np.testing.assert_array_equal(ds.read(1), [[0, 2, 1, 255],
                                                      [0, 255, 0, 255],
                                                      [255, 0, 255, 255]])

    def test_split_leakage_fails(self):
        self.c["tune_event_ids"] = [self.c["event_id"]]
        run = self.cli()
        self.assertEqual(run.returncode, 2)
        self.assertIn("held-out event", run.stderr)
        self.assertFalse((self.p / "out" / "metrics.json").exists())

    def test_wrong_grid_fails(self):
        raster(self.p / "valid.tif", np.ones((3,4)), shift=1)
        run = self.cli()
        self.assertEqual(run.returncode, 2)
        self.assertIn("grids must match", run.stderr)

    def test_uncurated_overlap_fails(self):
        box(self.p / "unburned.geojson", 500030, 5499910, 500090, 5500000)
        run = self.cli()
        self.assertEqual(run.returncode, 2)
        self.assertIn("labels overlap", run.stderr)

    def test_missing_footprint_fails(self):
        raster(self.p / "valid.tif", np.zeros((3,4)))
        run = self.cli()
        self.assertEqual(run.returncode, 2)
        self.assertIn("no evaluable pixels", run.stderr)

    def test_unknown_prediction_code_fails(self):
        raster(self.p / "prediction.tif", [[2, 0, 1, 1], [1, 1, 0, 1], [255, 1, 1, 1]])
        run = self.cli()
        self.assertEqual(run.returncode, 2)
        self.assertIn("unknown prediction code", run.stderr)


if __name__ == "__main__":
    unittest.main()

