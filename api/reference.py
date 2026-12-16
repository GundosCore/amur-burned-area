"""Материалы проверки на фиксированных участках, отдельно от пользовательских данных."""
import csv
import json
from pathlib import Path

from rasterio.features import geometry_mask
from rasterio.warp import transform_geom

REVIEW = Path("task3/review")
MODEL = Path("docs/02-model")
BOOST = Path("test/runs/boosting")
RUNS = {"dnbr": MODEL / "runs/dnbr-firemon.json", "rf": MODEL / "runs/random-forest.json",
        "catboost": BOOST / "catboost-run.json"}
CHECKS = {name: Path("test/runs") / f"{name}.json" for name in ("windows", "docker")}
CONTOUR = Path("docs/01-data/reference/selected_fire.geojson")
DEMO_SHA = (
    "7c8c1b14046eb9ae41d892e2a160208450460b00239064f546662962053db83a",
    "2f84abb2a21ce31622490d1340309b9e44b89da71ec89b8f292c08cff3cf7002",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def boost_card(card, report, split):
    """Привести поля отдельного эксперимента к формату карточек интерфейса."""
    if (card["run_id"] != report["mlflow_run"] or card["data"]["split_sha256"] != split
            or card["model"]["sha256"] != report["model"]["sha256"]
            or card["mask"]["fingerprint"] != report["mask"]["fingerprint"]):
        raise ValueError("Карточка CatBoost не соответствует эксперименту")
    metrics = {}
    for section, prefix in (("validation", "val"), ("test_arkhara", "test")):
        if card[section] != report[section]["catboost"]:
            raise ValueError("Метрики CatBoost не совпадают с отчётом")
        metrics.update({f"{prefix}_{name}": v for name, v in card[section].items()})
    for key in ("burned_px", "burned_ha"):
        metrics[f"test_{key}_full_window"] = card["test_arkhara"][key]
    return {**card, "status": "Сохранён", "metrics": metrics,
            "params": {**card["params"], "split_sha256": split[:12]},
            "tags": {"mask_fingerprint": card["mask"]["fingerprint"], "git_commit": card["git_commit"],
                     "replay_command": card["replay_command"]}}


def evidence():
    comparison = read(MODEL / "comparison.json")
    runs = {key: read(path) for key, path in RUNS.items()}
    boost = read(BOOST / "comparison.json")
    runs["catboost"] = boost_card(runs["catboost"], boost, comparison["split_sha256"])
    for key, method in (("dnbr", "dnbr_firemon"), ("rf", "random_forest")):
        if runs[key]["run_id"] != comparison["mlflow_runs"][method]:
            raise ValueError("Карточка запуска не соответствует отчёту")
    with (REVIEW / "check_dates.csv").open(encoding="utf-8-sig") as src:
        dates = list(csv.DictReader(src))
    cases = []
    for item in read(REVIEW / "examples.json"):
        row, col = item["pixel_rc0"]
        observations = [{"date": obs["scene"].split("_")[2], "nbr": float(obs["NBR"])}
                        for obs in dates if obs["case"] == item["case"]]
        cases.append({"id": item["case"], "row": row, "col": col,
                      "dnbr": item["dnbr"], "observations": observations})
    checks = {name: read(path) for name, path in CHECKS.items()}
    return {"runs": runs, "cases": cases, "samples": comparison["samples"], "checks": checks,
            "boost_errors": boost["validation_false_positives_catboost"]}


def reference_layer(grid, valid, predictions):
    """Переносим вершинные координаты в CRS.Simple с началом в левом нижнем углу."""
    crs, transform, shape = grid
    shapes = [transform_geom("EPSG:4326", crs, feature["geometry"])
              for feature in read(CONTOUR)["features"]]
    inside = geometry_mask(shapes, shape, transform, invert=True) & valid
    lines = []
    inverse = ~transform
    for geometry in shapes:
        polygons = geometry["coordinates"]
        if geometry["type"] == "Polygon":
            polygons = [polygons]
        for polygon in polygons:
            for ring in polygon:
                line = []
                for x, y in ring:
                    col, row = inverse @ (x, y)
                    line.append([shape[0] - row, col])
                lines.append(line)
    count = int(inside.sum())
    hits = {key: int((mask[inside] == 1).sum()) for key, mask in predictions.items()}
    return {"lines": lines, "valid": count, "hits": hits}
