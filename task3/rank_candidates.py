"""List separated WGS84 review windows with FP pixels relative to the reference."""
import argparse
import heapq
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform
from rasterio.windows import Window


def rank(path, size, limit):
    options = []
    with rasterio.open(path) as ds:
        if not ds.crs or ds.count != 1 or ds.nodata != 255:
            raise ValueError("Expected the evaluator's georeferenced disagreement raster")
        for r in range(0, ds.height, size):
            for c in range(0, ds.width, size):
                w = Window(c, r, min(size, ds.width-c), min(size, ds.height-r))
                ar = ds.read(1, window=w)
                y, x = np.where(ar == 1)
                if not len(y):
                    continue
                i = int(np.argmin((y-np.mean(y))**2+(x-np.mean(x))**2))
                item = (len(y), -(r+int(y[i])), -(c+int(x[i])), int(np.sum(ar!=255)))
                if len(options) < limit * 8:
                    heapq.heappush(options, item)
                else:
                    heapq.heappushpop(options, item)
        out = []
        for n, yr, xc, evaluated in sorted(options, reverse=True):
            r, c = -yr, -xc
            if any((r-p["row"])**2+(c-p["col"])**2 < (size/2)**2 for p in out):
                continue
            x, y = ds.xy(r, c)
            lon, lat = transform(ds.crs, "EPSG:4326", [x], [y])
            # The count describes ranking tile, not a component or manually validated FP.
            out.append(dict(row=r, col=c, lat=lat[0], lon=lon[0],
                            fp_pixels_in_ranking_tile=n, evaluated_pixels_in_ranking_tile=evaluated,
                            status="candidate_not_reviewed"))
            if len(out) >= limit:
                break
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("disagreement", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--tile", type=int, default=128)
    p.add_argument("--limit", type=int, default=12)
    a = p.parse_args()
    if not 16 <= a.tile <= 512 or not 1 <= a.limit <= 200:
        p.error("tile 16..512, limit 1..200")
    items = rank(a.disagreement, a.tile, a.limit)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(items, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(items)} candidate windows; human verification required")
