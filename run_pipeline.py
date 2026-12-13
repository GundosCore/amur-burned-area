"""Подготовка, фиксированный прогноз, оценка и автономная карта Архаринского участка."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import rasterio

import build_map
import burn_mask
import compare_models
import prepare_data
from task3 import evaluator


DATA = Path("data/processed")
DOCS = Path("docs/01-data")
REPORTS = Path("reports/task3")
MASK = DATA / "mask.tif"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def assessment(pair, config):
    result = read_json(REPORTS / "metrics.json")
    overlap = read_json(REPORTS / "reference-overlap.json")
    if result["input_sha256"]["prediction"] != overlap["sha256"]["prediction"]:
        raise ValueError("Разные версии прогноза при оценке и проверке контура")
    cases = read_json(Path("task3/review/examples.json"))
    with Path("task3/review/check_dates.csv").open(encoding="utf-8") as file:
        observations = list(csv.DictReader(file))
    rings = []
    with rasterio.open(MASK) as src:
        polygons = evaluator.polys(DOCS / "reference/selected_fire.geojson", src.crs)
        inverse = ~src.transform
        for geometry in polygons:
            parts = geometry["coordinates"]
            if geometry["type"] == "Polygon":
                parts = [parts]
            for polygon in parts:
                for ring in polygon:
                    rings.append([inverse * (x, y) for x, y in ring])
        for case in cases:
            row, col = case["pixel_rc0"]
            values = [entry for entry in observations if entry["case"] == case["case"]]
            if len(values) != 6 or any(int(v["SCL"]) != 5 or
                    (int(v["row"]), int(v["col"])) != (row, col) for v in values):
                raise ValueError("Проверьте координаты и классы дополнительных наблюдений")
            case["check"] = (f"на всех шести снимках SCL 5 (открытый грунт). "
                             f"NBR 22 мая {values[3]['NBR']}, 30 мая {values[5]['NBR']}. "
                             "Отсутствие пожара независимо не подтверждено.")
            if src.read(1, window=rasterio.windows.Window(col, row, 1, 1)).item() != 1:
                raise ValueError(f"Изменился прогноз в точке {case['case']}")
    return {
        "event": pair["event_id"], "mask_sha256": result["input_sha256"]["prediction"],
        "threshold": config["frozen_parameters"]["threshold"],
        "rings": rings, "cases": cases,
        "evaluation": {
            "support": result["evaluation"], "conditional_metrics": result["metrics"],
            "overlap": overlap["full_window"], "note": result["interpretation"],
        },
    }


def main(rf=None):
    if rf is not None:
        if not rf.is_file():
            raise ValueError(f"Файл прогноза Random Forest не найден: {rf}")
        if rf.resolve() == MASK.resolve() or (MASK.exists() and rf.samefile(MASK)):
            raise ValueError("Для Random Forest нужен отдельный файл, отличный от mask.tif")
    config_path = Path("task3/amur.config.json").resolve()
    config = evaluator.read_config(config_path)
    params = config["frozen_parameters"]
    prepare_data.prepare(DOCS / "pair.json", extent=True)
    pair = read_json(DATA / "pair.json")
    if pair["event_id"] != config["event_id"]:
        raise ValueError("Событие не совпадает с паспортом оценки")
    valid = DATA / "valid.tif"
    stats = burn_mask.predict(DATA / "before", DATA / "after", valid, MASK,
                              params["threshold"], params["scale"], params["offset"])
    burn_mask.verify_output(MASK, valid, stats)
    metrics = evaluator.run(config_path, REPORTS.resolve())
    subprocess.run([
        sys.executable, "task3/audit_reference.py", "--prediction", MASK, "--valid", valid,
        "--reference", DOCS / "reference/selected_fire.geojson", "--passport", DATA / "pair.json",
        "--extent-mask", DATA / "extent/inside.tif", "--out", REPORTS / "reference-overlap.json",
    ], check=True, stdout=subprocess.DEVNULL)
    review = assessment(pair, config)
    build_map.build(DATA, DATA / "map.html", MASK, assessment=review)
    print(f"Гарь по прогнозу: {stats['burned_ha']:.2f} га. Покрытие контура: {metrics['recall']:.2%}")
    print("Карта: data/processed/map.html")
    if rf is not None:
        comparison = compare_models.compare(config_path, rf, review)
        review["comparison"] = comparison
        build_map.build(DATA, DATA / "comparison.html", MASK, assessment=review)
        report = REPORTS / "comparison.json"
        report.write_text(json.dumps(comparison["summary"], ensure_ascii=False,
                                     indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Сравнение: data/processed/comparison.html и {report}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rf", type=Path, help="Дополнительный прогноз Random Forest в GeoTIFF")
    args = parser.parse_args()
    try:
        main(args.rf)
    except (ValueError, OSError, rasterio.errors.RasterioError) as error:
        parser.exit(1, f"Ошибка: {error}\n")
