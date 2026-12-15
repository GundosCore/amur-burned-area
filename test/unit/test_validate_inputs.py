import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from validate_inputs import validate


class ValidateInputsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.before, self.after, self.mask = root / "before", root / "after", root / "valid.tif"
        for folder in (self.before, self.after):
            folder.mkdir()
            for band in ("B8A", "B12"):
                self.write(folder / f"{band}.tif", [42, 42, 42, 255])
        self.write(self.mask, [1, 1, 0, 255])

    def write(self, path, values, shift=0, crs="EPSG:32652"):
        with rasterio.open(path, "w", driver="GTiff", width=2, height=2, count=1,
                           dtype="uint8", nodata=255, crs=crs,
                           transform=from_origin(500000 + shift, 5500000, 20, 20)) as dst:
            dst.write(np.array(values, dtype="uint8").reshape(2, 2), 1)

    def check_pair(self):
        return validate(self.before, self.after, self.mask)

    def test_valid(self):
        self.assertEqual(self.check_pair(), (2, 4))

    def test_shifted_band(self):
        self.write(self.after / "B12.tif", [42] * 4, shift=20)
        with self.assertRaisesRegex(ValueError, "смещена"):
            self.check_pair()

    def test_command(self):
        args = [sys.executable, str(Path(__file__).resolve().parents[2] / "validate_inputs.py"),
                "--before", str(self.before), "--after", str(self.after), "--mask", str(self.mask)]
        result = subprocess.run(args, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(b"2/4", result.stdout)
        self.write(self.after / "B12.tif", [42] * 4, shift=20)
        result = subprocess.run(args, capture_output=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(b"B12.tif", result.stderr)

    def test_different_crs(self):
        self.write(self.mask, [1] * 4, crs="EPSG:32653")
        with self.assertRaisesRegex(ValueError, "CRS"):
            self.check_pair()

    def test_invalid_mask(self):
        for values, message in [([1, 2, 0, 255], "допустимы"),
                                ([0] * 4, "нет общих"),
                                ([1] * 4, "пропущенные")]:
            with self.subTest(values=values):
                self.write(self.mask, values)
                with self.assertRaisesRegex(ValueError, message):
                    self.check_pair()

    def test_missing_band(self):
        (self.after / "B12.tif").unlink()
        with self.assertRaises(rasterio.errors.RasterioIOError):
            self.check_pair()
