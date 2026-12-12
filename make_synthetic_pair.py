"""Синтетическая пара 6 × 6 пикселей для проверки burn_mask.py без спутниковых данных.

Значения DN похожи на Sentinel-2 L2A: лес до пожара B8A≈3000, B12≈1200;
гарь после пожара B8A≈1500, B12≈2000. Это не результат по Амурской области.
"""

import argparse
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

# UTM 52N, сетка 20 м, как в проекте.
CRS, TRANSFORM = "EPSG:32652", from_origin(600000, 5440000, 20, 20)


def make_pair(root: Path) -> None:
    rng = np.random.default_rng(2020)
    shape = (6, 6)
    nir_before = 3000 + rng.integers(-100, 100, shape)
    swir_before = 1200 + rng.integers(-50, 50, shape)
    nir_after = nir_before + rng.integers(-80, 80, shape)
    swir_after = swir_before + rng.integers(-40, 40, shape)
    fire = np.zeros(shape, dtype=bool)
    fire[1:4, 1:4] = True                     # гарь 3 × 3 = 9 пикселей
    nir_after[fire] = 1500 + rng.integers(-100, 100, fire.sum())
    swir_after[fire] = 2000 + rng.integers(-100, 100, fire.sum())
    nir_before[4, 4], swir_before[4, 4] = 3000, 1200  # NBR до = 0.4286
    nir_after[4, 4], swir_after[4, 4] = 2700, 1300    # NBR после = 0.35, dNBR = 0.0786 < 0.1
    nir_after[5, 0] = swir_after[5, 0] = 0    # нулевой знаменатель после пожара
    valid = np.ones(shape, dtype="uint8")
    valid[0, 5] = 0                           # облако: исключено маской пригодности
    layers = {"before/B8A.tif": nir_before, "before/B12.tif": swir_before,
              "after/B8A.tif": nir_after, "after/B12.tif": swir_after, "valid.tif": valid}
    for name, data in layers.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        dtype = "uint8" if name == "valid.tif" else "uint16"
        with rasterio.open(path, "w", driver="GTiff", width=shape[1], height=shape[0], count=1,
                           dtype=dtype, crs=CRS, transform=TRANSFORM) as dst:
            dst.write(data.astype(dtype), 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/processed/synthetic"))
    args = parser.parse_args()
    make_pair(args.out)
    print(f"Синтетическая пара записана в {args.out}")
