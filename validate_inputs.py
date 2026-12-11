"""Проверка подготовленных растров до расчёта dNBR."""

import argparse
from contextlib import ExitStack
from math import isclose
from pathlib import Path

import numpy as np
import rasterio


def validate(before: Path, after: Path, mask: Path) -> tuple[int, int]:
    bands = ("B8A", "B12")
    paths = [folder / f"{band}.tif" for folder in (before, after) for band in bands]
    with ExitStack() as stack:
        layers = [stack.enter_context(rasterio.open(path)) for path in [*paths, mask]]
        grid = layers[0]
        if not grid.crs or not grid.crs.is_projected:
            raise ValueError(f"{grid.name}: нужна проекционная система координат")
        if not isclose(grid.crs.linear_units_factor[1], 1):
            raise ValueError(f"{grid.name}: координаты должны быть в метрах")
        transform = grid.transform
        if not np.allclose([transform.a, transform.b, transform.d, transform.e],
                           [20, 0, 0, -20], rtol=0, atol=1e-6):
            raise ValueError(f"{grid.name}: ожидается сетка 20 м с севером сверху")

        for layer in layers:
            if layer.count != 1:
                raise ValueError(f"{layer.name}: ожидается один канал")
            if layer.crs != grid.crs or layer.shape != grid.shape:
                raise ValueError(f"{layer.name}: CRS или размеры отличаются от {grid.name}")
            if not layer.transform.almost_equals(transform, precision=1e-6):
                raise ValueError(f"{layer.name}: сетка пикселей смещена относительно {grid.name}")

        valid_mask = layers[-1]
        valid_count = 0
        for _, window in valid_mask.block_windows(1):
            values = valid_mask.read(1, window=window, masked=True)
            if not np.isin(values.compressed(), (0, 1)).all():
                raise ValueError(f"{mask}: допустимы только 0, 1 и объявленный NoData")
            valid = (values == 1).filled(False)
            valid_count += int(valid.sum())
            for layer in layers[:-1]:
                pixels = layer.read(1, window=window, masked=True)[valid]
                if np.ma.getmaskarray(pixels).any() or not np.isfinite(pixels.data).all():
                    raise ValueError(f"{layer.name}: маска считает пропущенные данные пригодными")
        if not valid_count:
            raise ValueError(f"{mask}: нет общих пригодных пикселей")
        return valid_count, grid.width * grid.height


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True, type=Path, help="Каталог B8A.tif и B12.tif до пожара")
    parser.add_argument("--after", required=True, type=Path, help="Каталог тех же каналов после пожара")
    parser.add_argument("--mask", required=True, type=Path, help="Общая маска пригодности")
    args = parser.parse_args()
    if args.before.resolve() == args.after.resolve():
        parser.exit(1, "Ошибка: для двух дат указан один каталог\n")
    try:
        valid, total = validate(args.before, args.after, args.mask)
    except (ValueError, rasterio.errors.RasterioError, OSError) as exc:
        parser.exit(1, f"Ошибка: {exc}\n")
    print(f"Пригодные пиксели: {valid}/{total} ({valid / total:.1%})")


if __name__ == "__main__":
    main()
