"""Контракт переносимой пары и контроль опубликованных прогнозов."""
import base64
import hashlib
import unittest
from unittest.mock import patch

import numpy as np
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from api.analysis import analyze, CATBOOST, FOREST, read_scene
from api.demo import BANDS, DEMO


def scene(nir, *, x=582200, valid=1, names=BANDS, date=None):
    a = np.full((6, 2, 2), 0.1, dtype="float32")
    a[3] = nir
    a[5] = valid
    a[5, 0, 0] = 0
    with MemoryFile() as f:
        with f.open(driver="GTiff", width=2, height=2, count=6, dtype="float32",
                    transform=from_origin(x, 5486480, 20, 20), crs="EPSG:32652") as dst:
            dst.write(a)
            dst.descriptions = names
            if date:
                dst.update_tags(date=date)
        return f.read()


class AnalysisTest(unittest.TestCase):
    def test_mask_area_and_export(self):
        result = analyze(scene(.4), scene(.1), "dnbr")
        layer = result["layers"]["dnbr"]
        self.assertEqual((layer["pixels"], layer["ha"]), (3, .12))
        self.assertEqual(result["report"]["excluded"], 1)
        file = base64.b64decode(layer["tiff"])
        self.assertEqual(hashlib.sha256(file).hexdigest(), layer["sha256"])
        with MemoryFile(file) as mem, mem.open() as src:
            self.assertEqual(src.nodata, 255)
            self.assertEqual(src.crs.to_epsg(), 32652)
            np.testing.assert_array_equal(src.read(1), [[255, 1], [1, 1]])

    def test_invalid_inputs(self):
        for raw in [b"invalid", scene(.2, valid=2), scene(.3, names=BANDS[::-1]), scene(2)]:
            with self.assertRaises(ValueError):
                read_scene(raw)
        for after in [scene(.1, x=582220), scene(.1, valid=0), scene(.4)]:
            with self.assertRaises(ValueError):
                analyze(scene(.4), after, "dnbr")

    def test_wrong_boost_checksum(self):
        from api.analysis import booster
        booster.cache_clear()
        with patch("api.analysis.CATBOOST") as path:
            path.read_bytes.return_value = b"changed"
            with self.assertRaisesRegex(RuntimeError, "CatBoost"):
                booster()

    def test_dates(self):
        for date in ["2020-02-31", "20200505", "май"]:
            with self.assertRaisesRegex(ValueError, "дата"):
                read_scene(scene(.4, date=date))
        with self.assertRaisesRegex(ValueError, "раньше"):
            analyze(scene(.4, date="2020-05-22"), scene(.1, date="2020-05-05"), "dnbr")

    def test_no_reference_for_different_inputs(self):
        for demo in (False, True):
            data = analyze(scene(.4), scene(.1), "dnbr", demo=demo)
            self.assertIsNone(data["reference"])
            self.assertNotIn("reference", data["report"])

    @unittest.skipUnless(CATBOOST.exists() and FOREST.exists() and (DEMO / "after.tif").exists(), "Нужны файлы DVC")
    def test_reference(self):
        pair = [(DEMO / f"{side}.tif").read_bytes() for side in ("before", "after")]
        data = analyze(*pair, demo=True)
        self.assertEqual(data["report"]["reference"],
                         {"valid": 67891, "hits": {"dnbr": 15226, "rf": 29666, "catboost": 27600}})
        self.assertTrue(data["reference"]["lines"])
        single = analyze(*pair, "catboost")
        self.assertEqual(list(single["layers"]), ["catboost"])
        self.assertEqual(single["report"]["models"]["catboost"], data["report"]["models"]["catboost"])
        self.assertIsNone(single["reference"])
        self.assertIsNone(analyze(*pair, "dnbr")["reference"])
        self.assertEqual(data["report"]["valid"], 313416)
        expected = {
            "dnbr": "264b8f67b2eacd42974574677f0945d9c4546c600e1860ae76c7303df4f633db",
            "catboost": "2c1274edf6f2072460c5750dc6d840ec1f0500603bc4182e831bd528b97e6963",
            "rf": "50c809e429e72774ef84bef97d40283e01f7dc56fba1be4af18412dd8e15038f",
        }
        for name, count in (("dnbr", 17021), ("rf", 31500), ("catboost", 29346)):
            layer = data["layers"][name]
            self.assertEqual(layer["pixels"], count)
            mask = base64.b64decode(layer["codes"])
            self.assertEqual(hashlib.sha256(mask).hexdigest(), expected[name])
            self.assertEqual(layer["pixels_sha256"], expected[name])
            self.assertEqual(mask[445 * 512 + 475], int(name == "dnbr"))
            self.assertEqual(mask[411 * 512 + 495], int(name == "dnbr"))
