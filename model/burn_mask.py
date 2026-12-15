"""Маска гари по порогу dNBR для пары снимков Sentinel-2 L2A.

Коды результата: 0 — фон, 1 — гарь, 255 — нет оценки.
"""

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from validate_inputs import validate

BANDS = ("B8A", "B12")
BACKGROUND, BURNED, NO_ESTIMATE = 0, 1, 255
# Граница «не горело / слабое выгорание» шкалы USGS FIREMON (Key, Benson, 2006).
# Зафиксирована до расчёта: событий для подбора порога в проекте пока нет.
DEFAULT_THRESHOLD = 0.1
THRESHOLD_SOURCE = "Key & Benson 2006, FIREMON: dNBR >= 0.1 — нижняя граница слабого выгорания"
# Sentinel-2 L2A: отражательная способность = (DN + BOA_ADD_OFFSET) / 10000.
DEFAULT_SCALE = 1e-4
DEFAULT_OFFSET = 0.0
REPO = Path(__file__).resolve().parents[1]


def reflectance(dn, scale=DEFAULT_SCALE, offset=DEFAULT_OFFSET):
    return (np.asarray(dn, dtype="float64") + offset) * scale


def nbr(nir, swir):
    """NBR = (B8A − B12) / (B8A + B12); при знаменателе <= 0 — NaN."""
    nir, swir = np.asarray(nir, dtype="float64"), np.asarray(swir, dtype="float64")
    denominator = nir + swir
    result = np.full(np.broadcast(nir, swir).shape, np.nan)
    np.divide(nir - swir, denominator, out=result, where=denominator > 0)
    return result


def classify(before, after, valid, threshold=DEFAULT_THRESHOLD,
             scale=DEFAULT_SCALE, offset=DEFAULT_OFFSET):
    """before/after — пары массивов DN (B8A, B12); valid — булева маска пригодности."""
    nbr_before = nbr(*(reflectance(band, scale, offset) for band in before))
    nbr_after = nbr(*(reflectance(band, scale, offset) for band in after))
    dnbr = nbr_before - nbr_after
    estimated = np.asarray(valid, dtype=bool) & np.isfinite(dnbr)
    codes = np.full(dnbr.shape, NO_ESTIMATE, dtype="uint8")
    codes[estimated] = np.where(dnbr[estimated] >= threshold, BURNED, BACKGROUND)
    return codes, dnbr


def band_paths(before: Path, after: Path):
    return [folder / f"{band}.tif" for folder in (before, after) for band in BANDS]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_hashes(before: Path, after: Path, mask: Path) -> dict:
    names = ["before_B8A", "before_B12", "after_B8A", "after_B12", "valid_mask"]
    return {name: sha256(path) for name, path in zip(names, [*band_paths(before, after), mask])}


def mask_fingerprint(path: Path) -> str:
    """Отпечаток геопривязки и значений маски, не зависящий от служебных байтов GeoTIFF."""
    digest = hashlib.sha256()
    with rasterio.open(path) as src:
        digest.update(src.crs.to_wkt().encode())
        digest.update(repr((tuple(src.transform), src.shape, src.dtypes[0], src.nodata)).encode())
        for _, window in src.block_windows(1):
            digest.update(src.read(1, window=window).tobytes())
    return digest.hexdigest()


def check_parameters(threshold, scale, offset) -> None:
    """dNBR лежит в [-2, 2]; масштаб положителен; все числа конечны."""
    values = {"threshold": threshold, "scale": scale, "offset": offset}
    for name, value in values.items():
        if not np.isfinite(value):
            raise ValueError(f"{name} должен быть конечным числом, получено {value}")
    if not -2 <= threshold <= 2:
        raise ValueError(f"порог dNBR должен лежать в [-2, 2], получено {threshold}")
    if scale <= 0:
        raise ValueError(f"scale должен быть больше 0, получено {scale}")


def check_output(out: Path, before: Path, after: Path, mask: Path) -> None:
    """Не даёт записать прогноз поверх входов или в каталоги дат."""
    if out.suffix.lower() not in (".tif", ".tiff"):
        raise ValueError(f"{out}: результат должен быть файлом .tif")
    target = out.resolve()
    if target == mask.resolve():
        raise ValueError(f"{out}: нельзя перезаписать маску пригодности")
    for folder in (before, after):
        if target.parent == folder.resolve():
            raise ValueError(f"{out}: нельзя писать результат в каталог входных снимков {folder}")


def predict(before: Path, after: Path, mask: Path, out: Path, threshold=DEFAULT_THRESHOLD,
            scale=DEFAULT_SCALE, offset=DEFAULT_OFFSET) -> dict:
    check_parameters(threshold, scale, offset)
    check_output(out, before, after, mask)
    validate(before, after, mask)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = np.zeros(256, dtype="int64")
    with rasterio.open(mask) as valid_src:
        profile = dict(driver="GTiff", width=valid_src.width, height=valid_src.height, count=1,
                       dtype="uint8", nodata=NO_ESTIMATE, crs=valid_src.crs,
                       transform=valid_src.transform, compress="deflate",
                       tiled=True, blockxsize=256, blockysize=256)
        pixel_ha = abs(valid_src.transform.a * valid_src.transform.e) / 10_000
        bands = [rasterio.open(path) for path in band_paths(before, after)]
        try:
            with rasterio.open(out, "w", **profile) as dst:
                for _, window in dst.block_windows(1):
                    valid = (valid_src.read(1, window=window, masked=True) == 1).filled(False)
                    data = []
                    for src in bands:
                        values = src.read(1, window=window, masked=True)
                        valid &= ~np.ma.getmaskarray(values)
                        data.append(values.data)
                    codes, _ = classify(data[:2], data[2:], valid, threshold, scale, offset)
                    counts += np.bincount(codes.ravel(), minlength=256)
                    dst.write(codes, 1, window=window)
        finally:
            for src in bands:
                src.close()
    valid_pixels = int(counts[BACKGROUND] + counts[BURNED])
    return {"valid_pixels": valid_pixels, "burned_pixels": int(counts[BURNED]),
            "no_estimate_pixels": int(counts[NO_ESTIMATE]),
            "burned_ha": round(float(counts[BURNED]) * pixel_ha, 4),
            "valid_fraction": round(valid_pixels / int(counts.sum()), 6)}


def verify_output(out: Path, reference: Path, stats: dict) -> None:
    """Повторно читает маску: та же сетка, что у входа, только коды 0/1/255, те же счётчики."""
    with rasterio.open(out) as res, rasterio.open(reference) as ref:
        if res.count != 1 or res.dtypes[0] != "uint8" or res.nodata != NO_ESTIMATE:
            raise ValueError(f"{out}: ожидается один канал uint8 с NoData {NO_ESTIMATE}")
        if res.crs != ref.crs or res.shape != ref.shape or res.transform != ref.transform:
            raise ValueError(f"{out}: геопривязка отличается от {reference}")
        counts = np.zeros(256, dtype="int64")
        for _, window in res.block_windows(1):
            counts += np.bincount(res.read(1, window=window).ravel(), minlength=256)
    allowed = {BACKGROUND, BURNED, NO_ESTIMATE}
    if set(np.flatnonzero(counts)) - allowed:
        raise ValueError(f"{out}: встречены коды вне {sorted(allowed)}")
    if (int(counts[BURNED]), int(counts[NO_ESTIMATE])) != (stats["burned_pixels"],
                                                           stats["no_estimate_pixels"]):
        raise ValueError(f"{out}: счётчики при повторном чтении не совпали")


def explain(before: Path, after: Path, mask: Path, row: int, col: int, threshold=DEFAULT_THRESHOLD,
            scale=DEFAULT_SCALE, offset=DEFAULT_OFFSET) -> str:
    """Расчёт по шагам для одного пикселя."""
    check_parameters(threshold, scale, offset)
    window = Window(col, row, 1, 1)
    raw = {}
    for path, name in zip(band_paths(before, after), ["до B8A", "до B12", "после B8A", "после B12"]):
        with rasterio.open(path) as src:
            value = src.read(1, window=window, masked=True)
            raw[name] = None if np.ma.getmaskarray(value)[0, 0] else float(value.data[0, 0])
    with rasterio.open(mask) as src:
        valid_value = int(src.read(1, window=window)[0, 0])
        x, y = src.xy(row, col)
        crs = src.crs.to_string()
    lines = [f"Пиксель строка {row}, столбец {col}; центр x={x:.1f}, y={y:.1f} ({crs})",
             f"Маска пригодности: {valid_value}"]
    if None in raw.values():
        missing = ", ".join(name for name, value in raw.items() if value is None)
        return "\n".join(lines + [f"Нет данных ({missing}) → код {NO_ESTIMATE}"])
    nbrs = {}
    for date in ("до", "после"):
        nir_dn, swir_dn = raw[f"{date} B8A"], raw[f"{date} B12"]
        nir, swir = float(reflectance(nir_dn, scale, offset)), float(reflectance(swir_dn, scale, offset))
        lines.append(f"{date}: B8A = ({nir_dn:g} + {offset:g}) × {scale:g} = {nir:.4f}; "
                     f"B12 = ({swir_dn:g} + {offset:g}) × {scale:g} = {swir:.4f}")
        nbrs[date] = float(nbr(nir, swir))
        if np.isnan(nbrs[date]):
            lines.append(f"  NBR {date}: знаменатель {nir:.4f} + {swir:.4f} <= 0 → не определён")
        else:
            lines.append(f"  NBR {date} = ({nir:.4f} − {swir:.4f}) / ({nir:.4f} + {swir:.4f}) "
                         f"= {nir - swir:.4f} / {nir + swir:.4f} = {nbrs[date]:.4f}")
    dnbr = nbrs["до"] - nbrs["после"]
    if valid_value != 1 or not np.isfinite(dnbr):
        reason = "пиксель исключён маской" if valid_value != 1 else "NBR не определён"
        return "\n".join(lines + [f"{reason} → код {NO_ESTIMATE}"])
    code = BURNED if dnbr >= threshold else BACKGROUND
    verdict = "гарь" if code == BURNED else "фон"
    lines.append(f"dNBR = {nbrs['до']:.4f} − ({nbrs['после']:.4f}) = {dnbr:.4f}")
    lines.append(f"{dnbr:.4f} {'>=' if code == BURNED else '<'} порог {threshold:g} → код {code} ({verdict})")
    return "\n".join(lines)


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def connect_mlflow(db: Path, name: str = "burn-mask"):
    import mlflow
    db = db.resolve()
    mlflow.set_tracking_uri(f"sqlite:///{db.as_posix()}")
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(db.parent / "mlartifacts").as_uri())
    mlflow.set_experiment(name)
    return mlflow


def describe_threshold(threshold: float, source: str | None = None) -> tuple[str, str]:
    """Источник порога и вид эксперимента для журнала: FIREMON только для порога по умолчанию."""
    if source:
        return source, f"порог {threshold:g}: {source}"
    if threshold == DEFAULT_THRESHOLD:
        return THRESHOLD_SOURCE, "порог FIREMON зафиксирован заранее, на проверочном событии не подбирался"
    return ("задан вручную через --threshold, источник не указан",
            f"порог {threshold:g} задан вручную; не выдавать за заранее зафиксированный")


def track(db: Path, args, stats: dict, hashes: dict, fingerprint: str) -> str:
    mlflow = connect_mlflow(db)
    source, kind = describe_threshold(args.threshold, getattr(args, "threshold_source", None))
    config = {"method": "dnbr_threshold", "threshold": args.threshold,
              "threshold_source": source, "scale": args.scale, "offset": args.offset,
              "bands": list(BANDS), "codes": {"background": BACKGROUND, "burned": BURNED,
                                              "no_estimate": NO_ESTIMATE}}
    dataset_version = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:12]
    with mlflow.start_run(run_name=args.event or "dnbr-threshold") as run:
        mlflow.log_params({"method": "dnbr_threshold", "threshold": args.threshold,
                           "scale": args.scale, "offset": args.offset,
                           "before": str(args.before), "after": str(args.after),
                           "mask": str(args.mask), "event": args.event or "",
                           "dataset_version": dataset_version})
        mlflow.log_metrics(stats)
        mlflow.set_tags({"threshold_source": source, "git_commit": git_commit(),
                         "mask_fingerprint": fingerprint,
                         "experiment_kind": kind,
                         "predict_command": shlex.join(sys.argv),
                         "replay_command": f"python burn_mask.py replay --run-id {run.info.run_id}",
                         **{f"sha256_{name}": value for name, value in hashes.items()}})
        mlflow.log_dict(config, "model/dnbr_threshold.json")
        mlflow.log_dict(hashes, "dataset/input_sha256.json")
        mlflow.log_artifact(str(args.out), "prediction")
        return run.info.run_id


def replay(db: Path, run_id: str, out: Path) -> tuple[bool, str]:
    """Повторяет прогноз по параметрам запуска и сравнивает отпечаток маски."""
    mlflow = connect_mlflow(db)
    run = mlflow.get_run(run_id)
    params, tags = run.data.params, run.data.tags
    before, after, mask = Path(params["before"]), Path(params["after"]), Path(params["mask"])
    hashes = input_hashes(before, after, mask)
    changed = [name for name, value in hashes.items() if tags.get(f"sha256_{name}") != value]
    if changed:
        return False, f"Входные файлы изменились с момента запуска: {', '.join(changed)}"
    stats = predict(before, after, mask, out, float(params["threshold"]),
                    float(params["scale"]), float(params["offset"]))
    verify_output(out, mask, stats)
    fingerprint = mask_fingerprint(out)
    same = fingerprint == tags["mask_fingerprint"]
    return same, (f"Порог {params['threshold']}, гарь {stats['burned_pixels']} пикс. "
                  f"({stats['burned_ha']} га). Отпечаток маски "
                  f"{'совпал' if same else 'НЕ совпал'}: {fingerprint[:16]}")


def export_run(db: Path, run_id: str, out: Path) -> dict:
    """Карточка запуска MLflow в JSON: её можно хранить в Git и читать без MLflow."""
    mlflow = connect_mlflow(db)
    run = mlflow.get_run(run_id)
    client = mlflow.MlflowClient()

    def artifacts(path=None):
        for item in client.list_artifacts(run_id, path):
            yield from artifacts(item.path) if item.is_dir else [item.path]

    card = {"run_id": run_id, "run_name": run.info.run_name, "status": run.info.status,
            "experiment": mlflow.get_experiment(run.info.experiment_id).name,
            "params": dict(sorted(run.data.params.items())),
            "metrics": dict(sorted(run.data.metrics.items())),
            "tags": {key: value for key, value in sorted(run.data.tags.items())
                     if not key.startswith("mlflow.")},
            "artifacts": sorted(artifacts())}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return card


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def inputs(sub):
        sub.add_argument("--before", required=True, type=Path, help="Каталог B8A.tif и B12.tif до пожара")
        sub.add_argument("--after", required=True, type=Path, help="Каталог тех же каналов после пожара")
        sub.add_argument("--mask", required=True, type=Path, help="Общая маска пригодности")
        sub.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Порог dNBR")
        sub.add_argument("--scale", type=float, default=DEFAULT_SCALE, help="Множитель DN → отражение")
        sub.add_argument("--offset", type=float, default=DEFAULT_OFFSET, help="BOA_ADD_OFFSET, например -1000")

    run = commands.add_parser("predict", help="Построить маску гари")
    inputs(run)
    run.add_argument("--out", required=True, type=Path, help="Итоговый GeoTIFF 0/1/255")
    run.add_argument("--track", action="store_true", help="Записать запуск в локальный MLflow")
    run.add_argument("--event", help="Название события для MLflow")
    run.add_argument("--threshold-source", help="Откуда взят порог, если он не FIREMON 0.1")
    pixel = commands.add_parser("explain", help="Расчёт по шагам для одного пикселя")
    inputs(pixel)
    pixel.add_argument("--row", required=True, type=int)
    pixel.add_argument("--col", required=True, type=int)
    again = commands.add_parser("replay", help="Повторить прогноз по run id из MLflow")
    again.add_argument("--run-id", required=True)
    again.add_argument("--out", type=Path, default=Path("data/processed/replay_mask.tif"))
    card = commands.add_parser("export-run", help="Сохранить карточку запуска MLflow в JSON")
    card.add_argument("--run-id", required=True)
    card.add_argument("--out", required=True, type=Path)
    for sub in (run, again, card):
        sub.add_argument("--mlflow-db", type=Path, default=REPO / "mlflow.db")
    args = parser.parse_args()

    try:
        if args.command == "explain":
            print(explain(args.before, args.after, args.mask, args.row, args.col,
                          args.threshold, args.scale, args.offset))
        elif args.command == "predict":
            stats = predict(args.before, args.after, args.mask, args.out,
                            args.threshold, args.scale, args.offset)
            verify_output(args.out, args.mask, stats)
            fingerprint = mask_fingerprint(args.out)
            print(f"Маска: {args.out} (порог dNBR {args.threshold:g})")
            print(f"Пригодные пиксели: {stats['valid_pixels']}, гарь: {stats['burned_pixels']} "
                  f"({stats['burned_ha']} га), нет оценки: {stats['no_estimate_pixels']}")
            print(f"Повторное чтение: сетка и коды в порядке; отпечаток {fingerprint[:16]}")
            if args.track:
                hashes = input_hashes(args.before, args.after, args.mask)
                run_id = track(args.mlflow_db, args, stats, hashes, fingerprint)
                print(f"MLflow run: {run_id}")
                print(f"Повтор: python burn_mask.py replay --run-id {run_id}")
        elif args.command == "export-run":
            card = export_run(args.mlflow_db, args.run_id, args.out)
            print(f"Карточка запуска {card['run_name']} записана в {args.out}")
        else:
            same, message = replay(args.mlflow_db, args.run_id, args.out)
            print(message)
            if not same:
                parser.exit(1)
    except (ValueError, rasterio.errors.RasterioError, OSError, KeyError) as exc:
        parser.exit(1, f"Ошибка: {exc}\n")


if __name__ == "__main__":
    main()
