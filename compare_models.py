"""Сравнение двух масок Архаринского участка на общей области наблюдений."""

import hashlib

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.io import MemoryFile

from build_map import check_grid, encode, measure
from task3 import evaluator


def paired_results(dnbr, rf, valid, burned, background, pixel_ha):
    if np.any(burned & background):
        raise ValueError("Разметки фона и гари пересекаются")
    common = valid & (dnbr != 255) & (rf != 255)
    labelled = common & (burned | background)
    positive = int(np.count_nonzero(common & burned))
    negative = int(np.count_nonzero(common & background))
    if not positive or not negative:
        raise ValueError("Для сравнения нужны общие наблюдения обоих классов")

    def score(codes):
        predicted = codes == 1
        scores = evaluator.metric_dict(*evaluator.counts(predicted, burned, labelled))
        return {
            **scores, "TN": negative - scores["FP"],
            "burned_ha": round(int(np.count_nonzero(common & predicted)) * pixel_ha, 4),
        }

    return {
        "common_pixels": int(common.sum()),
        "common_ha": round(int(common.sum()) * pixel_ha, 4),
        "burned_reference_pixels": positive, "background_pixels": negative,
        "different_pixels": int(np.count_nonzero(common & (dnbr != rf))),
        "dnbr": score(dnbr), "rf": score(rf),
    }


def compare(config_path, rf_path, assessment):
    config = evaluator.read_config(config_path)
    paths = {key: (config_path.parent / config[key]).resolve()
             for key in ("prediction", "valid_mask", "burned", "unburned")}
    if rf_path.samefile(paths["prediction"]):
        raise ValueError("Для второго метода требуется отдельный файл прогноза")
    hashes = {key: evaluator.sha(path) for key, path in paths.items()}
    if hashes["prediction"] != assessment["mask_sha256"] or config["event_id"] != assessment["event"]:
        raise ValueError("Исходный прогноз отличается от проверенного")
    # Читаем именно те байты GeoTIFF, которые будут выгружены из автономной карты.
    raw = rf_path.read_bytes()
    with rasterio.open(paths["valid_mask"]) as grid, rasterio.open(paths["prediction"]) as base, \
            MemoryFile(raw) as mem, mem.open() as src:
        check_grid(base, grid, 1)
        check_grid(src, grid, 1)
        if src.driver != "GTiff" or src.dtypes[0] != "uint8" or src.nodata != 255:
            raise ValueError("Для Random Forest нужен GeoTIFF uint8 с NoData 255")
        rf = src.read(1)
        if not np.array_equal(src.read_masks(1) == 0, rf == 255):
            raise ValueError("Внутренняя маска GeoTIFF расходится с кодом NoData")
        dnbr = base.read(1)
        valid = (grid.read(1, masked=True) == 1).filled(False)
        pixel_ha = abs(grid.transform.determinant) / 10_000
        rf_stats = measure(rf, valid, pixel_ha)
        dnbr_stats = measure(dnbr, valid, pixel_ha)
        burned, background = (
            rasterize(evaluator.polys(paths[key], grid.crs), out_shape=grid.shape,
                      transform=grid.transform, all_touched=False, skip_invalid=False,
                      dtype="uint8").astype(bool) for key in ("burned", "unburned")
        )
    cases = {}
    for item in assessment["cases"]:
        rc = tuple(item["pixel_rc0"])
        cases[item["case"]] = {"pixel_rc0": list(rc), "dnbr": int(dnbr[rc]), "rf": int(rf[rc])}
    summary = {
        "event": config["event_id"], "dates": [config["before_date"], config["after_date"]],
        "dnbr_threshold": assessment["threshold"],
        "sha256": {**hashes, "rf": hashlib.sha256(raw).hexdigest()},
        "full_window": {"dnbr": dnbr_stats, "rf": rf_stats},
        "paired": paired_results(dnbr, rf, valid, burned, background, pixel_ha),
        "cases": cases,
        "interpretation": (
            "Площади paired рассчитаны по всем общим наблюдениям. Метрики условные, "
            "только по сезонному контуру и четырём фоновым участкам на общей области. "
            "Точки A и B выбраны по dNBR. Разбиение данных Random Forest проверяется отдельно."
        ),
    }
    return {"summary": summary, "codes": encode(rf.tobytes()), "tiff": encode(raw)}
