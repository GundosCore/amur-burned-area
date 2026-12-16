"""Третий метод: CatBoost против Random Forest и порога dNBR на тех же выборках.

Выборки, признаки, метрики и построение маски берутся из rf_experiment.py без изменений:
тот же split.csv, те же пиксели train и validation (пара 17.04–05.05), та же область
оценки на Архаре (пара 05.05–22.05). На Архаре ничего не подбирается.

    run     обучение сетки CatBoost, выбор по IoU validation, маски, сравнение, MLflow
    replay  загрузка .cbm из запуска MLflow, повтор маски и сверка отпечатка;
            с --retrain дополнительно повторяет обучение и сверяет прогнозы

Формат стыковки: data/processed/catboost.cbm (CatBoostClassifier.save_model, format="cbm"),
вход predict — float32 (N, 15) в порядке rf_experiment.FEATURES, выход — метки 0 и 1.
"""

import argparse
import csv
import json
import shlex
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import rf_experiment as rf  # noqa: E402
from burn_mask import NO_ESTIMATE, connect_mlflow, git_commit, mask_fingerprint, sha256  # noqa: E402

FEATURES = rf.FEATURES
SEED = rf.SEED
# Сетка зафиксирована до обучения. Порядок — от простой модели к сложной:
# при равном IoU на validation выбирается первая (меньше глубина, затем меньше деревьев).
GRID = [{"depth": depth, "iterations": iterations}
        for depth in (4, 6) for iterations in (100, 250)]
FIXED = {"learning_rate": 0.1, "loss_function": "Logloss", "random_seed": SEED,
         "task_type": "CPU", "thread_count": 4, "allow_writing_files": False, "verbose": False}
PROBABILITY_THRESHOLD = 0.5      # стандартный порог predict(), не подбирался
MODEL_PATH = REPO / "data/processed/catboost.cbm"
MASK_PATH = REPO / "data/processed/mask_catboost.tif"
WORK = REPO / "data/processed/boosting"           # временные маски для сравнения
RUNS = REPO / "test/runs/boosting"                 # небольшие отчёты для репозитория
REFERENCE = Path("docs/01-data/reference/selected_fire.geojson")
BACKGROUND = Path("task3/review/background_visual_rois.geojson")
RUN_NAME = "catboost"
LABELS = {
    "validation": "Автоматическая разметка по сезонному слою Greenpeace: гарь — пиксели внутри "
                  "контура события, фон — пиксели не ближе 300 м к любому контуру, по трети "
                  "каждого уровня NDVI. Полевой проверки нет.",
    "test_arkhara": "Сезонный контур Greenpeace 39429 (гарь) и четыре визуально проверенных фоновых "
                    "окна B01–B04 из задачи №3 (484 пикселя). Вне них разметки нет.",
}


# --- модель и формат стыковки ---------------------------------------------------------

def check_features(X) -> np.ndarray:
    """Вход модели: float32, форма (N, 15), столбцы в порядке FEATURES."""
    if not isinstance(X, np.ndarray) or X.dtype != np.float32:
        raise ValueError("Признаки должны быть numpy float32")
    if X.ndim != 2 or X.shape[1] != len(FEATURES):
        raise ValueError(f"Ожидается форма (N, {len(FEATURES)}), получено {X.shape}")
    return X


def predict(model, X: np.ndarray) -> np.ndarray:
    """Метки 0/1 (uint8) для признаков в порядке FEATURES."""
    if list(model.feature_names_) != list(FEATURES):
        raise ValueError("Порядок признаков модели не совпадает с rf_experiment.FEATURES")
    check_features(X)
    if not len(X):
        return np.zeros(0, dtype="uint8")
    return np.asarray(model.predict(X)).astype("uint8").ravel()


class Codes:
    """Обёртка для rf.predict_rf: тот же вызов model.predict(X), но с проверкой входа."""

    def __init__(self, model):
        self.model = model

    def predict(self, X):
        return predict(self.model, X)


def fit(train: dict, params: dict):
    from catboost import CatBoostClassifier, Pool
    model = CatBoostClassifier(**FIXED, **params)
    model.fit(Pool(check_features(train["X"]), train["y"], feature_names=list(FEATURES)))
    return model


def choose(grid: list[dict]) -> dict:
    """Лучший IoU на validation; при равенстве — первая (более простая) настройка сетки."""
    best = grid[0]
    for item in grid[1:]:
        if item["iou"] > best["iou"]:
            best = item
    return best


def train(samples: dict):
    validation = samples["validation"]
    grid = []
    for params in GRID:
        model = fit(samples["train"], params)
        grid.append({**params, **scores(predict(model, validation["X"]), validation["y"]), "model": model})
    best = choose(grid)
    return best["model"], {k: best[k] for k in GRID[0]}, [
        {k: v for k, v in item.items() if k != "model"} for item in grid]


def save(model, path: Path = MODEL_PATH) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(path), format="cbm")
    return sha256(path)


def load(path: Path = MODEL_PATH):
    from catboost import CatBoostClassifier
    model = CatBoostClassifier()
    model.load_model(str(path), format="cbm")
    return model


# --- метрики --------------------------------------------------------------------------

def scores(pred: np.ndarray, truth: np.ndarray) -> dict:
    """Метрики rf_experiment.scores плюс TN."""
    result = rf.scores(pred, truth)
    tn = int(np.sum((pred == 0) & (truth == 0)))
    return {"tp": result["tp"], "tn": tn, "fp": result["fp"], "fn": result["fn"],
            **{k: result[k] for k in ("precision", "recall", "iou", "dice")}}


def mask_scores(path: Path, labels: np.ndarray) -> dict:
    """rf_experiment.evaluate_mask плюс TN и площадь в гектарах на всём окне."""
    import rasterio
    base = rf.evaluate_mask(path, labels)
    with rasterio.open(path) as src:
        codes = src.read(1)
        pixel_ha = abs(src.transform.a * src.transform.e) / 10_000
    area = labels != NO_ESTIMATE
    metrics = scores(codes[area], labels[area])
    return {**metrics, "eval_pixels": base["eval_pixels"], "eval_burned_px": base["eval_burned_px"],
            "eval_unburned_px": base["eval_unburned_px"], "burned_px": base["burned_px_full_window"],
            "burned_ha": round(base["burned_px_full_window"] * pixel_ha, 2)}


def utm_to_lonlat(xy: np.ndarray) -> list[tuple[float, float]]:
    from rasterio.warp import transform
    lon, lat = transform(f"EPSG:{rf.EPSG}", "EPSG:4326", xy[:, 0].tolist(), xy[:, 1].tolist())
    return list(zip(lon, lat))


def false_positives(samples: dict, codes: np.ndarray, limit: int = 2) -> list[dict]:
    """Первые фоновые пиксели validation, отнесённые CatBoost к гари (порядок выборки)."""
    validation = samples["validation"]
    index = np.flatnonzero((codes == 1) & (validation["y"] == 0))[:limit]
    points = utm_to_lonlat(validation["xy"][index]) if index.size else []
    X = validation["X"]
    return [{"x_utm": int(validation["xy"][i, 0]), "y_utm": int(validation["xy"][i, 1]),
             "lon": round(lon, 6), "lat": round(lat, 6),
             "surface": rf.SURFACES[int(validation["surface"][i])],
             "dNBR": round(float(X[i, FEATURES.index("dNBR")]), 4),
             "dNDVI": round(float(X[i, FEATURES.index("dNDVI")]), 4)}
            for i, (lon, lat) in zip(index, points)]


# --- эксперимент ----------------------------------------------------------------------

def inputs_sha256(data: Path) -> dict:
    files = [data / side / name for side in rf.SIDES for name in ("RGB.tif", "B8A.tif", "B12.tif")]
    return {str(path.relative_to(data)).replace("\\", "/"): sha256(path)
            for path in files + [data / "valid.tif"]}


def run(data: Path, reference: Path, background: Path, db: Path, track: bool) -> dict:
    import catboost
    split_rows = rf.read_split()
    samples = rf.build_samples(split_rows)
    validation = samples["validation"]

    model, best, grid = train(samples)
    model_sha = save(model)
    rf_model, rf_best, _ = rf.train_rf(samples)

    val_codes = {"dnbr_firemon": rf.dnbr_rule(validation["X"]),
                 "random_forest": rf_model.predict(validation["X"]).astype("uint8"),
                 "catboost": predict(model, validation["X"])}
    val = {name: scores(codes, validation["y"]) for name, codes in val_codes.items()}
    surface_fp = {rf.SURFACES[code]: {"pixels": int(m.sum()),
                                      **{name: int(np.sum(codes[m] == 1)) for name, codes in val_codes.items()}}
                  for code in rf.SURFACES for m in [validation["surface"] == code]}

    WORK.mkdir(parents=True, exist_ok=True)
    masks = {"dnbr_firemon": WORK / "mask_dnbr.tif", "random_forest": WORK / "mask_rf.tif",
             "catboost": MASK_PATH}
    rf.predict(data / "before", data / "after", data / "valid.tif", masks["dnbr_firemon"], scale=1, offset=0)
    rf.predict_rf(rf_model, data, masks["random_forest"])
    stats = rf.predict_rf(Codes(model), data, masks["catboost"])

    # Проверка формата стыковки: новая копия модели из .cbm даёт ту же маску.
    copy = WORK / "mask_catboost_loaded.tif"
    rf.predict_rf(Codes(load(MODEL_PATH)), data, copy)
    fingerprint = mask_fingerprint(masks["catboost"])
    if mask_fingerprint(copy) != fingerprint:
        raise ValueError("Маска модели, загруженной из .cbm, не совпала с исходной")

    labels = rf.evaluation_area(data, reference, background)
    test = {name: mask_scores(path, labels) for name, path in masks.items()}
    importance = dict(sorted(zip(FEATURES, (round(float(v), 2) for v in model.get_feature_importance())),
                             key=lambda item: -item[1]))
    counts = {split: {"events": [r["event_id"] for r in split_rows if r["split"] == split],
                      "positive": int((s["y"] == 1).sum()), "negative": int((s["y"] == 0).sum())}
              for split, s in samples.items()}
    report = {
        "catboost_version": catboost.__version__,
        "git_commit": git_commit(),
        "data": {"split_sha256": sha256(rf.SPLIT), "events_sha256": sha256(rf.EVENTS),
                 "dev_pair": "-".join(rf.DEV_PAIR), "test_pair": "-".join(rf.TEST_PAIR),
                 "inputs_sha256": inputs_sha256(data)},
        "samples": counts,
        "catboost_params": {**FIXED, **best, "probability_threshold": PROBABILITY_THRESHOLD},
        "random_forest_params": {**rf.RF_FIXED, **rf_best},
        "grid_validation": grid,
        "labels": LABELS,
        "validation": {**val, "false_positives_by_surface": surface_fp},
        "validation_false_positives_catboost": false_positives(samples, val_codes["catboost"]),
        "test_arkhara": {"evaluation_area": "valid × (контур Greenpeace 39429 ∪ фоновые окна B01–B04)",
                         **test},
        "feature_importance_catboost": importance,
        "model": {"path": "data/processed/catboost.cbm", "sha256": model_sha, "format": "cbm",
                  "input": f"float32 (N, {len(FEATURES)}) в порядке rf_experiment.FEATURES",
                  "output": "метки 0 (фон) и 1 (гарь); маска 255 вне пригодных пикселей",
                  "features": list(FEATURES), "loaded_copy_mask_matches": True},
        "mask": {"path": "data/processed/mask_catboost.tif", "fingerprint": fingerprint, **stats},
    }
    if track:
        report["mlflow_run"] = log_run(db, report, data, reference, background)
    write_reports(report)
    return report


def log_run(db: Path, report: dict, data: Path, reference: Path, background: Path) -> str:
    mlflow = connect_mlflow(db, rf.EXPERIMENT)
    flat = lambda prefix, d: {f"{prefix}_{k}": v for k, v in d.items()
                              if isinstance(v, (int, float)) and not isinstance(v, bool)}
    with mlflow.start_run(run_name=RUN_NAME) as run:
        params = {k: v for k, v in report["catboost_params"].items()
                  if k not in ("verbose", "allow_writing_files")}
        mlflow.log_params({
            **params, "method": "catboost", "catboost_version": report["catboost_version"],
            "features": ",".join(FEATURES), "data": str(data).replace("\\", "/"),
            "reference": str(reference).replace("\\", "/"), "background": str(background).replace("\\", "/"),
            "split_sha256": report["data"]["split_sha256"][:12], "events_sha256": report["data"]["events_sha256"][:12],
            "dev_pair": report["data"]["dev_pair"], "test_pair": report["data"]["test_pair"],
            "split_rule": rf.SPLIT_RULE, "train_positive": report["samples"]["train"]["positive"],
            "train_negative": report["samples"]["train"]["negative"]})
        mlflow.log_metrics({
            **flat("val", report["validation"]["catboost"]),
            **flat("test", report["test_arkhara"]["catboost"]),
            **{f"grid_iou_depth{g['depth']}_iter{g['iterations']}": g["iou"] for g in report["grid_validation"]}})
        mlflow.set_tags({
            "git_commit": report["git_commit"], "command": shlex.join(sys.argv), "seed": str(SEED),
            "split_sha256": report["data"]["split_sha256"], "model_sha256": report["model"]["sha256"],
            "mask_fingerprint": report["mask"]["fingerprint"],
            "inputs_sha256": json.dumps(report["data"]["inputs_sha256"]),
            "train_events": ",".join(report["samples"]["train"]["events"]),
            "validation_events": ",".join(report["samples"]["validation"]["events"]),
            "test_event": rf.TEST_ID,
            "limitation": "обучение и подбор на паре 17.04–05.05, проверка на Архаре 05.05–22.05; "
                          "на Архаре ничего не подбиралось, порог вероятности 0,5",
            "replay_command": f"python model/boosting.py replay --run-id {run.info.run_id}"})
        mlflow.log_artifact(str(MODEL_PATH), "model")
        mlflow.log_artifact(str(MASK_PATH), "prediction")
        mlflow.log_artifact(str(rf.SPLIT), "dataset")
        return run.info.run_id


def replay(db: Path, run_id: str, out: Path, retrain: bool) -> tuple[bool, list[str]]:
    mlflow = connect_mlflow(db, rf.EXPERIMENT)
    run = mlflow.get_run(run_id)
    tags, params = run.data.tags, run.data.params
    local = Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=f"model/{MODEL_PATH.name}"))
    lines, ok = [], True
    model_ok = sha256(local) == tags["model_sha256"]
    lines.append(f"SHA-256 модели из MLflow {'совпал' if model_ok else 'НЕ совпал'}: {sha256(local)[:16]}")
    data = REPO / params["data"] if not Path(params["data"]).is_absolute() else Path(params["data"])
    inputs_ok = inputs_sha256(data) == json.loads(tags["inputs_sha256"])
    lines.append(f"SHA-256 входных снимков {'совпали' if inputs_ok else 'НЕ совпали'}")
    stats = rf.predict_rf(Codes(load(local)), data, out)
    fingerprint = mask_fingerprint(out)
    mask_ok = fingerprint == tags["mask_fingerprint"]
    lines.append(f"Маска: гарь {stats['burned_pixels']} пикс. ({stats['burned_ha']} га). "
                 f"Отпечаток {'совпал' if mask_ok else 'НЕ совпал'}: {fingerprint[:16]}")
    ok = model_ok and inputs_ok and mask_ok
    if retrain:
        samples = rf.build_samples(rf.read_split())
        again = fit(samples["train"], {"depth": int(params["depth"]), "iterations": int(params["iterations"])})
        retrained = out.with_name(out.stem + "_retrained.tif")
        rf.predict_rf(Codes(again), data, retrained)
        same = mask_fingerprint(retrained) == tags["mask_fingerprint"]
        lines.append(f"Повторное обучение с seed {params['random_seed']}: отпечаток маски "
                     f"{'совпал' if same else 'НЕ совпал'}. Байты .cbm отличаются из-за времени "
                     f"обучения и model_guid в метаданных файла.")
        ok = ok and same
    return ok, lines


# --- отчёты в test/runs/boosting ------------------------------------------------------

METHODS = {"dnbr_firemon": "dNBR ≥ 0,10", "random_forest": "Random Forest", "catboost": "CatBoost"}


def comparison_table(report: dict) -> str:
    def row(name, part):
        m = report[part][name]
        cells = [METHODS[name], m["tp"], m["tn"], m["fp"], m["fn"], m["precision"], m["recall"],
                 m["iou"], m["dice"]]
        if part == "test_arkhara":
            cells.append(f"{m['burned_ha']:.2f}")
        return "| " + " | ".join(str(c) for c in cells) + " |"
    head = "| Метод | TP | TN | FP | FN | Precision | Recall | IoU | Dice |"
    out = ["### Validation (пара 17.04–05.05, два события)", "", head, "|---" * 9 + "|",
           *[row(n, "validation") for n in METHODS], "",
           "### Архара (пара 05.05–22.05, только итоговая проверка)", "",
           head[:-1] + " | Гарь в окне, га |", "|---" * 10 + "|",
           *[row(n, "test_arkhara") for n in METHODS]]
    return "\n".join(out) + "\n"


def write_reports(report: dict) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    with open(RUNS / "candidates.csv", "w", newline="", encoding="utf-8") as file:
        columns = ["depth", "iterations", "learning_rate", "tp", "tn", "fp", "fn", "precision",
                   "recall", "iou", "dice", "chosen"]
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        best = report["catboost_params"]
        for item in report["grid_validation"]:
            writer.writerow({**item, "learning_rate": FIXED["learning_rate"],
                             "chosen": item["depth"] == best["depth"] and item["iterations"] == best["iterations"]})
    (RUNS / "comparison.md").write_text(comparison_table(report), encoding="utf-8")
    if "mlflow_run" in report:
        card = {"run_id": report["mlflow_run"], "experiment": rf.EXPERIMENT, "run_name": RUN_NAME,
                "catboost_version": report["catboost_version"], "git_commit": report["git_commit"],
                "seed": SEED, "params": report["catboost_params"], "data": report["data"],
                "validation": report["validation"]["catboost"], "test_arkhara": report["test_arkhara"]["catboost"],
                "model": report["model"], "mask": report["mask"],
                "artifacts": ["model/catboost.cbm", "prediction/mask_catboost.tif", "dataset/split.csv"],
                "replay_command": f"python model/boosting.py replay --run-id {report['mlflow_run']}"}
        (RUNS / "catboost-run.json").write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    go = commands.add_parser("run")
    go.add_argument("--data", type=Path, default=Path("data/processed"))
    go.add_argument("--reference", type=Path, default=REFERENCE)
    go.add_argument("--background", type=Path, default=BACKGROUND)
    go.add_argument("--track", action="store_true")
    again = commands.add_parser("replay")
    again.add_argument("--run-id", required=True)
    again.add_argument("--out", type=Path, default=WORK / "replay_mask_catboost.tif")
    again.add_argument("--retrain", action="store_true", help="Повторить обучение и сверить маску")
    for sub in (go, again):
        sub.add_argument("--mlflow-db", type=Path, default=REPO / "mlflow.db")
    args = parser.parse_args()
    try:
        if args.command == "run":
            report = run(args.data, args.reference, args.background, args.mlflow_db, args.track)
            print(comparison_table(report))
            print(json.dumps({k: report[k] for k in ("catboost_version", "catboost_params", "model", "mask",
                                                     "mlflow_run") if k in report}, ensure_ascii=False, indent=2))
        else:
            ok, lines = replay(args.mlflow_db, args.run_id, args.out, args.retrain)
            print("\n".join(lines))
            if not ok:
                parser.exit(1)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Ошибка: {exc}\n")


if __name__ == "__main__":
    main()
