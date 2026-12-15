import json
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import numpy as np

import prepare_data as prep


class PreparationTest(unittest.TestCase):
    def setUp(self):
        self.pair = json.loads(
            (Path(__file__).resolve().parents[2] / "docs/01-data/pair.json").read_text(
                encoding="utf-8"
            )
        )
        self.params = self.pair["raw_dn"]

    def test_aoi_precision_and_round_trip(self):
        frame = prep.aoi_geometry(self.pair)
        coords = np.array(frame["coordinates"])
        np.testing.assert_array_equal(coords, coords.round(9))
        restored = prep.transform_geom(4326, self.pair["epsg"], frame)
        expected = prep.rectangle(self.pair["bounds_utm"], 200)
        np.testing.assert_allclose(restored["coordinates"], expected["coordinates"],
                                   atol=0.001, rtol=0)

    def test_reflectance_and_offset(self):
        dn = np.array([[0, 2500]], dtype="uint16")
        out = prep.reflectance(dn, self.params)
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.isnan(out[0, 0]))
        self.assertEqual(out[0, 1], 0.25)
        np.testing.assert_allclose(
            prep.reflectance(dn, dict(self.params, offset=-0.1)), [[np.nan, 0.15]]
        )

    def test_rgb_order_mean_and_nodata(self):
        rgb = np.array(
            [[1000, 2000, 0, 2000], [3000, 4000, 2000, 2000]], dtype="uint16"
        )
        raw = {"B04": rgb, "B03": np.full_like(rgb, 500), "B02": np.full_like(rgb, 300)}
        raw.update({b: np.full((1, 2), 2500, "uint16") for b in ("B8A", "B12")})
        raw["SCL"] = np.array([[4, 5]], dtype="uint8")
        out = prep.channels(raw, self.pair)
        np.testing.assert_allclose(out["RGB"][:, 0, 0], [0.25, 0.05, 0.03])
        self.assertTrue(np.isnan(out["RGB"][0, 0, 1]))
        np.testing.assert_array_equal(out["valid"], [[1, 0]])
        raw["B12"][0, 0] = 0
        self.assertFalse(prep.channels(raw, self.pair)["valid"].any())

    def test_intersection_and_scl(self):
        scl = np.array([[4, 5, 3, 8, 9, 10, 11, 0, 2, 7, 6, 1]], dtype="uint8")
        raw = {b: np.full((2, 24), 500, "uint16") for b in ("B04", "B03", "B02")}
        raw.update({b: np.full(scl.shape, 500, "uint16") for b in ("B8A", "B12")})
        before = prep.channels(dict(raw, SCL=scl), self.pair)["valid"]
        after = prep.channels(dict(raw, SCL=np.roll(scl, 1)), self.pair)["valid"]
        np.testing.assert_array_equal(before, np.isin(scl, [4, 5]))
        np.testing.assert_array_equal(
            prep.intersect(before, after), [[0, 1] + [0] * 10]
        )

    def test_missing_band_before_download(self):
        del self.pair["scenes"]["20200522"]["assets"]["B12"]
        with self.assertRaisesRegex(ValueError, "20200522.*B12"):
            prep.check_pair(self.pair)

    def test_wrong_scene_and_grid(self):
        scene = self.pair["scenes"]["20200522"]
        scene["assets"]["B02"] = self.pair["scenes"]["20200505"]["assets"]["B02"]
        with self.assertRaisesRegex(ValueError, "20200522.*B02"):
            prep.check_pair(self.pair)
        self.pair["width"] += 1
        with self.assertRaisesRegex(ValueError, "границ"):
            prep.check_pair(self.pair)

    def test_shifted_passport_cannot_reuse_the_same_windows(self):
        source = Path(__file__).resolve().parents[2] / "docs/01-data"
        self.pair["affine_row_major"][2] += 20
        for i in (0, 2):
            self.pair["bounds_utm"][i] += 20
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            Path("pair.json").write_text(json.dumps(self.pair))
            Path("pixels.json").write_bytes((source / "pixels.json").read_bytes())
            with self.assertRaisesRegex(ValueError, "сетк"):
                prep.prepare(Path("pair.json"))

    def test_reference_checks(self):
        folder = Path(__file__).resolve().parents[2] / "docs/01-data"
        digest = json.loads((folder / "pixels.json").read_text(encoding="utf-8"))[
            "geometry"
        ]
        source = folder / "reference/selected_fire.geojson"
        prep.check_reference(source, self.pair, digest)
        self.pair["reference_area_attribute_ha"] += 1
        with self.assertRaisesRegex(ValueError, "Площадь"):
            prep.check_reference(source, self.pair, digest)
        with self.assertRaisesRegex(ValueError, "сумма"):
            prep.check_reference(source, self.pair, "0" * 64)

    def test_output_hash_rejects_equal_counts_in_different_locations(self):
        good = np.array([[1, 0]], dtype="uint8")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "valid.tif"
            with self.assertRaisesRegex(ValueError, "пиксели"):
                prep.write_layer(
                    path,
                    1 - good,
                    ("valid",),
                    None,
                    prep.check_pair(self.pair),
                    "EPSG:32652",
                    prep.digest(good),
                )
            self.assertFalse(path.exists())

    def test_damaged_numpy_header_is_a_cache_miss(self):
        values = np.array([[2500]], dtype="uint16")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "band.npy"
            np.save(path, values)
            content = bytearray(path.read_bytes())
            content[11] ^= 1
            path.write_bytes(content)
            with patch("prepare_data.download", return_value=values) as get:
                arr, reused = prep.cached(
                    path, prep.digest(values), values.shape, values.dtype, source=()
                )
            self.assertFalse(reused)
            get.assert_called_once_with()
            np.testing.assert_array_equal(arr, values)
            np.testing.assert_array_equal(np.load(path, allow_pickle=False), values)

    def test_range_reader_requests_only_needed_bytes(self):
        replies = [
            self.response(b"abcd", "bytes 0-3/12"),
            self.response(b"kl", "bytes 10-11/12"),
        ]
        with patch("prepare_data.urlopen", side_effect=replies) as fetch:
            header, size = prep.fetch_range("https://example.org/x", 0, 4)
            with prep.RangeFile("https://example.org/x", header, size) as src:
                self.assertEqual(src.read(2), b"ab")
                self.assertEqual(src.tell(), 2)
                self.assertEqual(src.seek(-2, 2), 10)
                self.assertEqual(src.read(5), b"kl")
                self.assertEqual(src.read(1), b"")
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(fetch.call_args.args[0].get_header("Range"), "bytes=10-11")

    @staticmethod
    def response(data, content_range):
        import io

        response = io.BytesIO(data)
        response.status = 206
        response.headers = {"Content-Range": content_range}
        return response

    def test_invalid_range_and_short_read_fail(self):
        for data, header in [
            (b"ab", "bytes 0-3/9"),
            (b"abcd", "bytes 2-5/9"),
            (b"abcd", ""),
        ]:
            with (
                patch("prepare_data.urlopen", return_value=self.response(data, header)),
                self.assertRaises(OSError),
            ):
                prep.fetch_range("https://example.org/x", 0, 4)

    def test_unicode_error_falls_back_to_python(self):
        err = UnicodeDecodeError("utf-8", b"\xc4", 0, 1, "invalid continuation byte")
        with (
            patch("prepare_data.rio.open", side_effect=err),
            patch("prepare_data.python_download", return_value="ok") as fallback,
            patch("prepare_data.USE_PYTHON_HTTP", False),
        ):
            self.assertEqual(
                prep.download("https://example.org/B04.tif", self.pair, 2), "ok"
            )
            fallback.assert_called_once_with(
                "https://example.org/B04.tif", self.pair, 2
            )

    def test_cache_recovery_and_retry(self):
        values = np.array([[2500]], dtype="uint16")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.npy"
            args = (path, prep.digest(values), (1, 1), "uint16")
            with (
                patch("prepare_data.time.sleep"),
                patch(
                    "prepare_data.download",
                    side_effect=[OSError("timeout"), values, values],
                ) as get,
            ):
                arr, reused = prep.cached(*args, source=())
                self.assertFalse(reused)
                np.testing.assert_array_equal(values, arr)
                self.assertTrue(prep.cached(*args, source=())[1])
                np.save(path, values + 1)
                self.assertFalse(prep.cached(*args, source=())[1])
                self.assertEqual(get.call_count, 3)
            path.write_bytes(b"partial")
            with (
                patch("prepare_data.time.sleep"),
                patch("prepare_data.download", side_effect=OSError("timeout")) as get,
            ):
                with self.assertRaisesRegex(OSError, "timeout"):
                    prep.cached(*args, source=())
                self.assertEqual(get.call_count, 3)
            self.assertEqual(path.read_bytes(), b"partial")


if __name__ == "__main__":
    unittest.main()
