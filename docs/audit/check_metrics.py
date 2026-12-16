"""Сверка отчётов трёх методов с карточками запусков и таблицами проекта."""

import argparse
from copy import deepcopy
from decimal import Decimal
import json
from pathlib import Path
import re
import sys


MODEL = Path("docs/02-model")
BOOST = Path("test/runs/boosting")
CARDS = {
    "dnbr_firemon": MODEL / "runs/dnbr-firemon.json",
    "random_forest": MODEL / "runs/random-forest.json",
}
REPORT = MODEL / "comparison.json"
PAIR = Path("docs/01-data/pair.json")
OVERLAP = Path("task3/reference-overlap.json")
MODEL_README = MODEL / "README.md"
ROOT_README = Path("README.md")


def load(root, path):
    return json.loads((root / path).read_text(encoding="utf-8"), parse_float=Decimal)


def number(value):
    """JSON calls use int/Decimal; text parsing is kept separate."""
    if type(value) not in (int, Decimal) or not Decimal(value).is_finite():
        raise ValueError(f"ожидалось конечное число, получено {value!r}")
    return Decimal(value)


def count(value):
    val = number(value)
    if val < 0 or val != val.to_integral_value():
        raise ValueError(f"ожидалось целое неотрицательное число, получено {value!r}")
    return int(val)


def text_numbers(cell):
    if re.search(r"[-−–—]\s*\d", cell):
        raise ValueError(f"отрицательное значение в таблице: {cell.strip()}")
    return [
        Decimal(token.replace(" ", "").replace(",", "."))
        for token in re.findall(r"\d+(?: \d{3})*(?:,\d+)?", cell)
    ]


def row_value(markdown, label, column):
    matches = [
        line.strip().strip("|").split("|")
        for line in markdown.splitlines()
        if line.startswith("|") and line.split("|")[1].strip() == label
    ]
    if len(matches) != 1:
        raise ValueError(f"не найдена единственная строка таблицы {label!r}")
    if column >= len(matches[0]):
        raise ValueError(f"нет столбца {column} в строке {label!r}")
    return text_numbers(matches[0][column])


def fractions(tp, fp, fn):
    return {
        "precision": (tp, tp + fp),
        "recall": (tp, tp + fn),
        "iou": (tp, tp + fp + fn),
        "dice": (2 * tp, 2 * tp + fp + fn),
    }


def ratio(numerator, denominator, digits):
    return round(Decimal(numerator) / Decimal(denominator), digits) if denominator else None


class Audit:
    def __init__(self):
        self.failures = []

    def check(self, name, actual, published, source, formula=""):
        expected = None if published is None else number(published)
        ok = actual == expected
        print(f"{'OK' if ok else 'FAIL'} {name}{formula}: "
              f"расчёт={actual}, опубликовано={expected} [{source}]")
        if not ok:
            self.failures.append(name)

    def structure(self, name, ok):
        if not ok:
            print(f"FAIL {name}")
            self.failures.append(name)


def read_inputs(root):
    return (
        {method: load(root, path)["metrics"] for method, path in CARDS.items()},
        load(root, REPORT),
        load(root, PAIR),
        load(root, OVERLAP),
        (root / MODEL_README).read_text(encoding="utf-8"),
        (root / ROOT_README).read_text(encoding="utf-8"),
        load(root, BOOST / "catboost-run.json"),
        load(root, BOOST / "comparison.json"),
    )


def audit(data):
    cards, report, pair, overlap, model_md, root_md, card, boost = data
    checks = Audit()
    sample = report["samples"]["validation"]
    positive, negative = count(sample["positive"]), count(sample["negative"])
    dx, cross_x, _, cross_y, dy, _ = map(number, pair["affine_row_major"])
    if dx <= 0 or dy >= 0 or cross_x != 0 or cross_y != 0:
        raise ValueError("площадь проверяется для неповёрнутой прямоугольной сетки")
    pixel_m2 = dx * abs(dy)
    print(f"Сетка [{PAIR}:affine_row_major]: {dx} × {abs(dy)} м, {pixel_m2 / 10000} га/пиксель")
    root_ious = re.search(
        r"IoU составил \*\*(\d+,\d+) у Random Forest\*\*, \*\*(\d+,\d+) у CatBoost\*\* и \*\*(\d+,\d+) у dNBR\*\*",
        root_md,
    )
    if root_ious is None:
        raise ValueError(f"не найдены значения IoU в {ROOT_README}")

    for column, (method, path) in enumerate(CARDS.items(), start=1):
        m = cards[method]
        print(f"\n{method} / validation: [{path}:metrics.val_*]")
        validation = report["validation"][method]
        tp, fp, fn = (count(m[f"val_{key}"]) for key in ("tp", "fp", "fn"))
        checks.check("TP+FN", tp + fn, positive, f"{REPORT}:samples.validation.positive")
        table_counts = row_value(model_md, "Валидация, TP / FP / FN", column)
        for key, actual, published in zip(("tp", "fp", "fn"), (tp, fp, fn), table_counts, strict=True):
            checks.check(key.upper(), actual, count(validation[key]), f"{REPORT}:validation.{method}.{key}")
            checks.check(key.upper(), actual, count(published), str(MODEL_README))
        tn = negative - fp
        checks.structure("FP не может превышать число фоновых пикселей", tn >= 0)
        if "val_tn" in m:
            checks.check("TN", tn, count(m["val_tn"]), f"{path}:metrics.val_tn")
        else:
            print(f"TN={tn} = {negative} − {fp}; выведено из {REPORT}:samples.validation.negative "
                  f"и {path}:metrics.val_fp, в карточке val_tn отсутствует.")
        if "tn" in validation:
            checks.check("TN", tn, count(validation["tn"]), f"{REPORT}:validation.{method}.tn")
        table = (
            row_value(model_md, "Валидация, precision / recall", column)
            + row_value(model_md, "Валидация, IoU / Dice", column)
        )
        for (metric, (num, den)), published in zip(fractions(tp, fp, fn).items(), table, strict=True):
            actual = ratio(num, den, 4)
            formula = f" ({num}/{den})"
            checks.check(f"val_{metric}", actual, m[f"val_{metric}"], f"{path}:metrics.val_{metric}", formula)
            checks.check(f"val_{metric}", actual, validation[metric], f"{REPORT}:validation.{method}.{metric}", formula)
            checks.check(f"val_{metric}", actual, published, str(MODEL_README), formula)
            if metric == "iou":
                root_iou = Decimal(root_ious.group(3 if column == 1 else 1).replace(",", "."))
                checks.check("val_iou", actual, root_iou, str(ROOT_README), formula)

        print(f"\n{method} / Архара: площадь полного пригодного окна")
        px = count(m["test_burned_px_full_window"])
        ha = ratio(px * pixel_m2, 10000, 2)
        formula = f" га ({px} × {pixel_m2} / 10000)"
        arkhara = report["test_arkhara"][method]
        checks.check("пиксели", px, count(arkhara["burned_px_full_window"]),
                     f"{REPORT}:test_arkhara.{method}.burned_px_full_window")
        checks.check("площадь", ha, arkhara["burned_ha_full_window"],
                     f"{REPORT}:test_arkhara.{method}.burned_ha_full_window", formula)
        checks.check("площадь", ha, m["test_burned_ha_full_window"],
                     f"{path}:metrics.test_burned_ha_full_window", formula)
        model_px, model_ha = row_value(model_md, "Гарь во всём окне", column)
        checks.check("пиксели", px, count(model_px), str(MODEL_README))
        checks.check("площадь", ha, model_ha, str(MODEL_README), formula)
        label = "dNBR ≥ 0,10" if method == "dnbr_firemon" else "Random Forest"
        (root_ha,) = row_value(root_md, label, 1)
        checks.check("площадь", ha, root_ha, str(ROOT_README), formula)
        if method == "dnbr_firemon":
            window = overlap["full_window"]
            checks.check("пиксели", px, count(window["all_predicted_burn_pixels"]),
                         f"{OVERLAP}:full_window.all_predicted_burn_pixels")
            checks.check("площадь", ha, window["all_predicted_burn_grid_ha"],
                         f"{OVERLAP}:full_window.all_predicted_burn_grid_ha", formula)

    print("\nCatBoost / validation и Архара")
    checks.structure("Разбиение CatBoost", card["data"]["split_sha256"] ==
                     boost["data"]["split_sha256"] == report["split_sha256"])
    checks.structure("Запуск CatBoost", card["run_id"] == boost["mlflow_run"])
    for section in ("validation", "test_arkhara"):
        row = card[section]
        published = boost[section]["catboost"]
        tp, fp, fn, tn = (count(row[k]) for k in ("tp", "fp", "fn", "tn"))
        for key in ("tp", "fp", "fn", "tn"):
            checks.check(key, count(row[key]), count(published[key]), section)
        support = report["test_arkhara"]["random_forest"]
        val = section == "validation"
        checks.check("TP+FN", tp + fn, positive if val else support["eval_burned_px"], section)
        checks.check("TN+FP", tn + fp, negative if val else support["eval_unburned_px"], section)
        for key, (num, den) in fractions(tp, fp, fn).items():
            value = ratio(num, den, 4)
            checks.check(key, value, row[key], str(BOOST / "catboost-run.json"))
            checks.check(key, value, published[key], str(BOOST / "comparison.json"))
            if val and key == "iou":
                checks.check(key, value, Decimal(root_ious.group(2).replace(",", ".")), str(ROOT_README))
    px = count(card["mask"]["burned_pixels"])
    ha = ratio(px * pixel_m2, 10000, 2)
    for source, record in (("catboost-run.json", card["test_arkhara"]),
                           ("comparison.json", boost["test_arkhara"]["catboost"])):
        checks.check("пиксели", px, count(record["burned_px"]), source)
        checks.check("площадь", ha, record["burned_ha"], source)
    (root_ha,) = row_value(root_md, "CatBoost", 1)
    checks.check("площадь", ha, root_ha, str(ROOT_README))
    print(f"\nИтог: {'FAIL' if checks.failures else 'OK'}, расхождений: {len(checks.failures)}")
    return int(bool(checks.failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--mutate", action="store_true",
                        help="заменить только опубликованный dNBR val_iou в памяти; ожидается код 1")
    args = parser.parse_args()
    try:
        data = read_inputs(args.root)
        if args.mutate:
            data = deepcopy(data)
            data[0]["dnbr_firemon"]["val_iou"] = Decimal("0.8000")
            print("Отрицательная проверка: val_iou dNBR = 0.8000 только в памяти.")
        return audit(data)
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError) as exc:
        print(f"FAIL входные данные: {exc}; итог: 1", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
