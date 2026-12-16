"""Проверка данных, из которых строятся диаграммы и матрицы."""
import unittest

from api.reference import BOOST, MODEL, evidence, read


class EvidenceTest(unittest.TestCase):
    def test_platforms(self):
        data = evidence()
        windows, docker = (data["checks"][key] for key in ("windows", "docker"))
        for key in ("crs", "x", "y", "width", "height", "pixel_m", "dates", "input_sha256",
                    "forest_sha256", "catboost_sha256", "reference", "valid", "excluded"):
            self.assertEqual(windows[key], docker[key])
        for method, run in data["runs"].items():
            first = windows["models"][method]
            second = docker["models"][method]
            self.assertEqual(first["pixels_sha256"], second["pixels_sha256"])
            self.assertEqual(first["pixels"], run["metrics"]["test_burned_px_full_window"])
            self.assertEqual(windows["reference"]["hits"][method], run["metrics"]["test_tp"])

    def test_scores_and_support(self):
        info = evidence()
        experiment = read(MODEL / "comparison.json")
        for key, method in (("dnbr", "dnbr_firemon"), ("rf", "random_forest"), ("catboost", "catboost")):
            run = info["runs"][key]
            if key == "catboost":
                experiment = read(BOOST / "comparison.json")
                fingerprint = experiment["mask"]["fingerprint"]
                self.assertEqual(len(info["boost_errors"]), 2)
            else:
                fingerprint = experiment["masks"][method]["fingerprint"]
            self.assertEqual(run["tags"]["mask_fingerprint"], fingerprint)
            for prefix, section in (("val", "validation"), ("test", "test_arkhara")):
                m = run["metrics"]
                tp, fp, fn = (m[f"{prefix}_{name}"] for name in ("tp", "fp", "fn"))
                positive = info["samples"]["validation"]["positive"] if prefix == "val" else m["test_eval_burned_px"]
                negative = info["samples"]["validation"]["negative"] if prefix == "val" else m["test_eval_unburned_px"]
                self.assertEqual(tp + fn, positive)
                self.assertLessEqual(fp, negative)
                for name, value in {"iou": tp / (tp + fp + fn),
                                    "precision": tp / (tp + fp), "recall": tp / positive,
                                    "dice": 2 * tp / (2 * tp + fp + fn)}.items():
                    self.assertEqual(m[f"{prefix}_{name}"], round(value, 4))
                    self.assertEqual(m[f"{prefix}_{name}"], experiment[section][method][name])

    def test_review_points(self):
        cases = evidence()["cases"]
        self.assertEqual([item["id"] for item in cases], ["A", "B"])
        for case in cases:
            observations = {item["date"]: item["nbr"] for item in case["observations"]}
            self.assertEqual(len(observations), 6)
            self.assertAlmostEqual(observations["20200505"] - observations["20200522"],
                                   case["dnbr"], delta=.000011)
