"""Вычисления на одной паре подготовленных окон Sentinel-2."""
import base64
import hashlib
import io
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.io import MemoryFile

from api.demo import BANDS
from api.reference import DEMO_SHA, reference_layer
from model.burn_mask import classify, DEFAULT_THRESHOLD
from model.rf_experiment import features, FEATURES

FOREST = Path("model/artifacts/forest.skops")
FOREST_SHA = "d1a9ed4903c782e43f72eda06f34ad1a60126cbf4c1ddcf2f8cee43b665b779c"
MAX_SIZE = 30 * 1024**2
MAX_PIXELS = 1024**2
CATBOOST = Path("model/artifacts/catboost.cbm")
CATBOOST_SHA = "3a1ec5c2e18e99f272e89f201558ba2ea3dfa0cd11806c19297e95f02aa30e6f"
METHODS = {"dnbr": "dNBR", "rf": "Random Forest", "catboost": "CatBoost"}


@lru_cache(maxsize=1)
def booster():
    from catboost import CatBoostClassifier
    content = CATBOOST.read_bytes()
    if hashlib.sha256(content).hexdigest() != CATBOOST_SHA:
        raise RuntimeError("Контрольная сумма CatBoost не совпала. Восстановите модель из DVC.")
    model = CatBoostClassifier()
    model.load_model(blob=content, format="cbm")
    if list(model.feature_names_) != list(FEATURES):
        raise RuntimeError("Нарушен порядок признаков CatBoost.")
    return model


@lru_cache(maxsize=1)
def forest():
    import skops.io
    if hashlib.sha256(FOREST.read_bytes()).hexdigest() != FOREST_SHA:
        raise RuntimeError("Контрольная сумма Random Forest не совпала. Восстановите модель из DVC.")
    model = skops.io.load(FOREST, trusted=["sklearn.tree._tree.Tree"])
    model.n_jobs = 2
    return model


def read_scene(raw):
    if len(raw) > MAX_SIZE or raw[:4] not in (b"II*\x00", b"MM\x00*"):
        raise ValueError("Нужен обычный GeoTIFF до 30 МБ на дату.")
    try:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_PAM_ENABLED="NO"), \
                MemoryFile(raw) as mem, mem.open(driver="GTiff") as src:
            if src.driver != "GTiff" or src.width * src.height > MAX_PIXELS or max(src.shape) > 2048:
                raise ValueError("Слишком большой растр. Максимум 1 048 576 пикселей и 2048 по стороне.")
            if src.descriptions != BANDS or set(src.dtypes) != {"float32"}:
                raise ValueError("Нужны шесть подписанных каналов Float32 в порядке " + ", ".join(BANDS))
            t = src.transform
            if not (src.crs and src.crs.is_projected and src.crs.linear_units_factor[1] == 1
                    and np.allclose([t.a, t.b, t.d, t.e], [20, 0, 0, -20], atol=1e-7, rtol=0)
                    and np.isfinite(list(t)).all()):
                raise ValueError("Требуется проекция в метрах и сетка 20 × 20 м без поворота.")
            pixels = src.read()
            if not np.isin(pixels[5], [0, 1]).all():
                raise ValueError("Канал valid должен содержать только 0 и 1.")
            values = pixels[:5, pixels[5] == 1]
            if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
                raise ValueError("Для пригодных пикселей ожидается отражение в диапазоне 0–1.")
            pixels[:5, pixels[5] == 0] = 0
            taken = src.tags().get("date")
            if taken:
                try:
                    if date.fromisoformat(taken).isoformat() != taken:
                        raise ValueError
                except ValueError as exc:
                    raise ValueError("Ожидается дата снимка в формате ГГГГ-ММ-ДД.") from exc
            return pixels, (src.crs, t, src.shape), taken
    except rasterio.errors.RasterioError as exc:
        raise ValueError("Невозможно прочитать GeoTIFF. Проверьте формат файла.") from exc


def encoded(data):
    return base64.b64encode(data).decode("ascii")


def png(pixels):
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return "data:image/png;base64," + encoded(buffer.getvalue())


def preview(scene):
    rgb = np.moveaxis(scene[:3], 0, 2)
    return png((np.clip(rgb * 3.65, 0, 1) ** 0.79 * 255).astype("uint8"))


def result(name, mask, grid):
    crs, transform, (height, width) = grid
    with MemoryFile() as output:
        with output.open(driver="GTiff", width=width, height=height, count=1, dtype="uint8",
                         nodata=255, crs=crs, transform=transform, compress="deflate",
                         tiled=True, blockxsize=256, blockysize=256) as dst:
            dst.write(mask, 1)
        file = output.read()
    count = int((mask == 1).sum())
    colors = np.array([[0, 0, 0, 0], [255, 108, 24, 255], [101, 114, 132, 200]], dtype="uint8")
    return {"name": METHODS[name], "pixels": count, "ha": round(count * 0.04, 2),
            "sha256": hashlib.sha256(file).hexdigest(),
            "pixels_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
            "overlay": png(colors[np.where(mask == 255, 2, mask)]),
            "codes": encoded(mask.tobytes()), "tiff": encoded(file)}


def analyze(before, after, method="all", *, demo=False):
    if method not in (*METHODS, "all"):
        raise ValueError("Неизвестный метод.")
    a, grid, first = read_scene(before)
    b, grid2, last = read_scene(after)
    if grid != grid2:
        raise ValueError("Не совпадают размер, проекция или положение пикселей снимков.")
    if first and last and first >= last:
        raise ValueError("Снимок «до» должен быть снят раньше снимка «после».")
    if before == after:
        raise ValueError("Выбраны два одинаковых файла.")
    crs, t, (height, width) = grid
    valid = (a[5] == 1) & (b[5] == 1)
    # Одинаковая область расчёта для всех методов, включая знаменатели NDVI.
    for scene in (a, b):
        valid &= (scene[3] + scene[0] > 0) & (scene[3] + scene[4] > 0)
    if not valid.any():
        raise ValueError("Нет общих пригодных пикселей для расчёта.")
    mask, dnbr = classify(a[3:5], b[3:5], valid, scale=1)
    predictions = {}
    if method in ("all", "dnbr"):
        predictions["dnbr"] = mask
    learned = [key for key in ("rf", "catboost") if method in ("all", key)]
    if learned:
        for key in learned:
            predictions[key] = np.full(valid.shape, 255, dtype="uint8")
        for start in range(0, height, 128):
            rows = slice(start, start + 128)
            ok = valid[rows]
            if ok.any():
                x = features(*({k: scene[i, rows][ok] for i, k in
                                [(0, "B04"), (3, "B8A"), (4, "B12")]} for scene in (a, b)))
                if "rf" in learned:
                    predictions["rf"][rows][ok] = forest().predict(x)
                if "catboost" in learned:
                    predictions["catboost"][rows][ok] = booster().predict(x, thread_count=2)
    outputs = {key: result(key, codes, grid) for key, codes in predictions.items()}
    report = {"crs": str(crs), "width": width, "height": height, "x": t.c, "y": t.f,
              "pixel_m": 20, "dates": [first, last], "valid": int(valid.sum()),
              "excluded": int(valid.size - valid.sum()), "threshold": DEFAULT_THRESHOLD,
              "input_sha256": [hashlib.sha256(data).hexdigest() for data in (before, after)],
              "models": {k: {field: item[field] for field in ("name", "ha", "pixels", "sha256", "pixels_sha256")}
                         for k, item in outputs.items()}}
    if "rf" in outputs:
        report["forest_sha256"] = FOREST_SHA
    if "catboost" in outputs:
        report["catboost_sha256"] = CATBOOST_SHA
    reference = None
    if demo and tuple(report["input_sha256"]) == DEMO_SHA:
        reference = reference_layer(grid, valid, predictions)
        report["reference"] = {key: reference[key] for key in ("valid", "hits")}
    return {"report": report, "before": preview(a), "after": preview(b), "reference": reference,
            "dnbr": encoded(dnbr.astype("<f4").tobytes()), "layers": outputs}
