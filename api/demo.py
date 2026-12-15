"""Сборка переносимой пары Sentinel-2 из результатов run_pipeline.py."""
from pathlib import Path

import numpy as np
import rasterio

BANDS = ("B04", "B03", "B02", "B8A", "B12", "valid")
DEMO = Path("data/demo")


def make_pair(source=Path("data/processed"), output=DEMO):
    output.mkdir(parents=True, exist_ok=True)
    for date, side in (("2020-05-05", "before"), ("2020-05-22", "after")):
        layers = []
        for name in ("RGB", "B8A", "B12", "valid"):
            with rasterio.open(source / side / f"{name}.tif") as src:
                layers.extend(src.read())
                grid = (src.crs, src.transform, src.width, src.height)
                if name == "RGB":
                    reference = grid
                if grid != reference:
                    raise ValueError(f"Сетка {side}/{name} отличается от RGB")
        crs, transform, width, height = reference
        with rasterio.open(output / f"{side}.tif", "w", driver="GTiff", count=6,
                           dtype="float32", crs=crs, transform=transform, width=width,
                           height=height, compress="deflate", predictor=3) as dst:
            dst.write(np.stack(layers))
            dst.descriptions = BANDS
            dst.update_tags(date=date, source="Copernicus Sentinel-2B L2A, modified")


if __name__ == "__main__":
    make_pair()
