import io
from contextlib import redirect_stdout
from pathlib import Path
import unittest

from docs.audit import check_metrics


ROOT = Path(__file__).resolve().parents[2]


class MetricsAuditTests(unittest.TestCase):
    def test_published_results(self):
        output = io.StringIO()
        with redirect_stdout(output):
            result = check_metrics.audit(check_metrics.read_inputs(ROOT))
        self.assertEqual(result, 0, output.getvalue())

    def test_wrong_boost_metrics(self):
        data = check_metrics.read_inputs(ROOT)
        data[-1]["validation"]["catboost"]["iou"] = 0
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(check_metrics.audit(data), 1)
        self.assertIn("FAIL iou", output.getvalue())

    def test_negative_table_values(self):
        for sign in ("-", "−", "− "):
            with self.subTest(sign=sign), self.assertRaises(ValueError):
                check_metrics.text_numbers(f"0,8342 / {sign}0,9096")

    def test_missing_column(self):
        with self.assertRaises(ValueError):
            check_metrics.row_value("| IoU | 0,8342 |", "IoU", 2)

    def test_wrong_table_count(self):
        data = list(check_metrics.read_inputs(ROOT))
        data[4] = data[4].replace("5 418 / 495 / 582", "5 417 / 495 / 582", 1)
        output = io.StringIO()
        with redirect_stdout(output):
            result = check_metrics.audit(data)
        self.assertEqual(result, 1)
        self.assertIn("FAIL TP", output.getvalue())
