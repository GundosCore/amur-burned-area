"""Автономная карта двух снимков и прогноза гари на сетке Sentinel-2."""

import argparse
import base64
import hashlib
import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.io import MemoryFile

from validate_inputs import validate


def encode(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def rgb_preview(path: Path, grid) -> str:
    """Одна шкала отражения на обе даты, без растяжки каждого снимка отдельно."""
    with rasterio.open(path) as src:
        check_grid(src, grid, 3)
        rgb = src.read(out_dtype="float32", masked=True).filled(np.nan)
    intensity = np.clip((np.nan_to_num(rgb) - 0.015) / 0.165, 0, 1)
    preview = np.round(255 * intensity ** 0.75).astype("uint8")
    with MemoryFile() as png:
        with png.open(driver="PNG", width=grid.width, height=grid.height,
                      count=3, dtype="uint8", transform=grid.transform) as dst:
            dst.write(preview)
        return encode(png.read())


def check_grid(src, grid, channels: int) -> None:
    if src.count != channels:
        raise ValueError(f"{src.name}: ожидалось каналов: {channels}")
    if src.crs != grid.crs or src.shape != grid.shape or not src.transform.almost_equals(
        grid.transform, precision=1e-6
    ):
        raise ValueError(f"{src.name}: сетка отличается от {grid.name}")


def measure(codes: np.ndarray, valid: np.ndarray, pixel_ha: float) -> dict:
    if not np.isin(codes, (0, 1, 255)).all():
        raise ValueError("В прогнозе допустимы только 0, 1 и 255")
    evaluated = codes != 255
    if np.any(evaluated & ~valid):
        raise ValueError("Прогноз содержит оценки за пределами маски пригодности")
    count = int(evaluated.sum())
    if not count:
        raise ValueError("Прогноз не содержит оценённых пикселей")
    burned = int(np.count_nonzero(codes == 1))
    return {
        "total_pixels": codes.size,
        "valid_pixels": int(valid.sum()),
        "evaluated_pixels": count,
        "burned_pixels": burned,
        "no_estimate_pixels": codes.size - count,
        "pixel_ha": pixel_ha,
        "burned_ha": round(burned * pixel_ha, 4),
        "evaluated_ha": round(count * pixel_ha, 4),
        "burned_pct_of_evaluated": round(100 * burned / count, 4),
    }


def render(data: Path, prediction: Path, pair: dict, threshold: float | None, assessment=None) -> str:
    dates = [datetime.strptime(pair["folders"][key], "%Y%m%d") for key in ("before", "after")]
    if dates[0] >= dates[1]:
        raise ValueError("Нарушена последовательность дат в паспорте")
    with rasterio.open(data / "valid.tif") as grid, rasterio.open(prediction) as src:
        check_grid(src, grid, 1)
        if src.dtypes[0] != "uint8" or src.nodata != 255:
            raise ValueError("Нужен прогноз uint8 с NoData 255")
        expected = rasterio.Affine(*pair["affine_row_major"])
        if (grid.shape != (pair["height"], pair["width"]) or grid.crs.to_epsg() != pair["epsg"]
                or not grid.transform.almost_equals(expected, precision=1e-6)):
            raise ValueError("Сетка маски не совпадает с паспортом пары")
        valid = (grid.read(1, masked=True) == 1).filled(False)
        codes = src.read(1)
        stats = measure(codes, valid, abs(grid.transform.determinant) / 10_000)
        before = rgb_preview(data / "before/RGB.tif", grid)
        after = rgb_preview(data / "after/RGB.tif", grid)

    tiff = prediction.read_bytes()
    report = {
        "event": pair["event_id"],
        "sensor": pair["sensor"],
        "credit": pair["imagery_source"]["credit"],
        "scene_ids": [pair["scenes"][date.strftime("%Y%m%d")]["stac_id"] for date in dates],
        "dates": [date.strftime("%d.%m.%Y") for date in dates],
        "epsg": pair["epsg"],
        "transform": pair["affine_row_major"],
        "width": pair["width"],
        "height": pair["height"],
        "threshold": threshold,
        "mask_sha256": hashlib.sha256(tiff).hexdigest(),
        **stats,
    }
    if assessment:
        if assessment["mask_sha256"] != report["mask_sha256"] or assessment["event"] != report["event"]:
            raise ValueError("Отчёт оценки относится к другому прогнозу")
        report["evaluation"] = assessment["evaluation"]
    payload = {"report": report, "before": before, "after": after, "assessment": assessment,
               "codes": encode(codes.tobytes()), "tiff": encode(tiff)}
    template = (Path(__file__).parent / "viewer/offline/map_template.html").read_text(encoding="utf-8")
    return template.replace("__MAP_DATA__", json.dumps(payload, allow_nan=False).replace("<", "\\u003c"))


def build(data: Path, output: Path, prediction: Path | None = None, *, assessment=None) -> None:
    if output.suffix.lower() != ".html":
        raise ValueError("Выходной файл должен иметь расширение .html")
    pair = json.loads((data / "pair.json").read_text(encoding="utf-8-sig"))
    before, after, valid = data / "before", data / "after", data / "valid.tif"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        threshold = assessment["threshold"] if assessment else None
        if prediction is None:
            try:
                import burn_mask
            except ModuleNotFoundError as exc:
                if exc.name != "burn_mask":
                    raise
                raise ValueError("Укажите готовую маску через --prediction или подключите burn_mask.py") from exc
            prediction = Path(tmp) / "mask.tif"
            threshold = burn_mask.DEFAULT_THRESHOLD
            params = pair["prepared_reflectance"]
            stats = burn_mask.predict(before, after, valid, prediction, threshold=threshold,
                                      scale=params["scale"], offset=params["offset"])
            burn_mask.verify_output(prediction, valid, stats)
        else:
            validate(before, after, valid)
        html = render(data, prediction, pair, threshold, assessment)
        temp = Path(tmp) / "map.html"
        temp.write_text(html, encoding="utf-8")
        temp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"),
                        help="Каталог с pair.json, valid.tif и папками before, after")
    parser.add_argument("--prediction", type=Path, help="Готовая маска вместо запуска burn_mask.py")
    parser.add_argument("--out", type=Path, default=Path("data/processed/map.html"))
    args = parser.parse_args()
    try:
        build(args.data, args.out, args.prediction)
    except (ValueError, KeyError, OSError, rasterio.errors.RasterioError) as error:
        parser.exit(1, f"Ошибка: {error}\n")
    print(f"Карта: {args.out}")
