"""Render a co-registered before/after comparison for manual review."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio as rio
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform, transform_geom
from rasterio.windows import Window, transform as window_transform


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("before", "after", "prediction", "reference", "disagreement", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--before-id", required=True)
    p.add_argument("--after-id", required=True)
    p.add_argument("--lon", required=True, type=float)
    p.add_argument("--lat", required=True, type=float)
    p.add_argument("--radius", type=int, default=64)
    p.add_argument("--burn-code", type=int, default=1)
    p.add_argument("--bands", nargs=3, type=int, default=[1, 2, 3])
    return p.parse_args()


def rgb_pair(srcs, grid, win, bands):
    pair = []
    for src in srcs:
        if not src.crs:
            raise ValueError(f"{src.name}: CRS missing")
        if min(bands) < 1 or max(bands) > src.count:
            raise ValueError(f"{src.name}: requested RGB bands do not exist")
        with WarpedVRT(
            src, crs=grid.crs, transform=grid.transform, width=grid.width,
            height=grid.height, dtype="float32", nodata=np.nan,
            resampling=Resampling.bilinear,
        ) as vrt:
            vals = vrt.read(bands, window=win, masked=True).filled(np.nan)
            pair.append(np.moveaxis(vals, 0, -1))
    # Same contrast stretch, fitted jointly to both dates, per displayed band.
    both = np.concatenate([a.reshape(-1, 3) for a in pair])
    if not np.all(np.isfinite(both).any(axis=0)):
        raise ValueError("RGB window has a band without finite samples")
    lo, hi = np.nanpercentile(both, (2, 98), axis=0)
    return [np.nan_to_num(np.clip((a - lo) / np.where(hi > lo, hi-lo, 1), 0, 1)) for a in pair]


def main():
    a = cli()
    if not 4 <= a.radius <= 512 or not (-180 <= a.lon <= 180 and -90 <= a.lat <= 90):
        raise SystemExit("Require radius 4..512 px and valid WGS84 lon/lat")
    with rio.open(a.prediction) as g, rio.open(a.disagreement) as err, rio.open(a.before) as before, rio.open(a.after) as after:
        if not g.crs or (g.crs, g.transform, g.shape) != (err.crs, err.transform, err.shape):
            raise SystemExit("Prediction and disagreement must be on the identical georeferenced grid")
        x, y = transform("EPSG:4326", g.crs, [a.lon], [a.lat])
        rr, cc = g.index(x[0], y[0])
        if not (0 <= rr < g.height and 0 <= cc < g.width):
            raise SystemExit("Center is outside prediction")
        r0, c0 = max(0, rr-a.radius), max(0, cc-a.radius)
        r1, c1 = min(g.height, rr+a.radius+1), min(g.width, cc+a.radius+1)
        win = Window(c0, r0, c1-c0, r1-r0)
        images = rgb_pair((before, after), g, win, a.bands)
        valid_prediction = g.read(1, window=win, masked=True)
        status = err.read(1, window=win, masked=True).filled(255)
        unknown = set(np.unique(status)) - {0, 1, 2, 255}
        if unknown:
            raise SystemExit(f"Unknown disagreement codes: {unknown}")
        ref = json.loads(a.reference.read_text(encoding="utf-8"))
        if ref.get("type") == "FeatureCollection":
            shapes = [f["geometry"] for f in ref["features"]]
        elif ref.get("type") == "Feature":
            shapes = [ref["geometry"]]
        else:
            shapes = [ref]
        if not shapes or any(not s or s["type"] not in {"Polygon", "MultiPolygon"} for s in shapes):
            raise SystemExit("Reference must contain verified burn polygons in WGS84 GeoJSON")
        tr = window_transform(win, g.transform)
        refmask = rasterize(
            [transform_geom("EPSG:4326", g.crs, s) for s in shapes],
            out_shape=status.shape, transform=tr, all_touched=False,
        )
        pred = np.ma.filled(valid_prediction == a.burn_code, False)
        cen = (cc-c0, rr-r0)
        h, w = status.shape
        fig, ax = plt.subplots(1, 3, figsize=(12, 4.8), layout="constrained")
        for axis, img, title in zip(ax[:2], images, [f"До: {a.before_id}", f"После: {a.after_id}"]):
            axis.imshow(img, interpolation="nearest")
            axis.set_title(title, fontsize=9)
        ax[2].imshow(images[1], interpolation="nearest")
        ax[2].imshow(
            np.ma.masked_where(~pred, pred), cmap=ListedColormap(["#ffd04b"]),
            alpha=.42, interpolation="nearest", vmin=0, vmax=1,
        )
        state = np.ma.masked_where(status == 0, status)
        ax[2].imshow(
            state, cmap=ListedColormap(["#f04c63", "#a94aff", "#263342"]),
            norm=BoundaryNorm([0.5, 1.5, 2.5, 256], 3),
            alpha=.55, interpolation="nearest",
        )
        if refmask.any():
            # Padding makes a contour visible even where the polygon meets the panel edge.
            ax[2].contour(np.arange(-1, w+1), np.arange(-1, h+1),
                          np.pad(refmask, 1), levels=[.5], colors=["#54effd"], linewidths=1.3)
        ax[2].set_title("Прогноз, опорный контур и расхождения", fontsize=9)
        for axis in ax:
            axis.plot(*cen, "+", color="white", markersize=11, markeredgewidth=1.5)
            axis.set(xlim=(-.5, w-.5), ylim=(h-.5, -.5))
            axis.set_axis_off()
        fig.suptitle(f"Кандидат на ручную проверку • lat {a.lat:.5f}, lon {a.lon:.5f} (WGS84) • {w} × {h} пикс.", fontsize=11)
        labels = [
            ("#ffd04b", "прогноз гари"), ("#54effd", "опорный контур"),
            ("#f04c63", "FP по опоре"), ("#a94aff", "FN по опоре"),
            ("#263342", "вне оценки"),
        ]
        ax[1].legend(handles=[Patch(color=c, label=l) for c, l in labels],
                     loc="upper center", bbox_to_anchor=(.5, -.04), ncol=5, frameon=False, fontsize=8)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.out, dpi=170)
        plt.close(fig)
        print(f"{a.out} | local FP candidates: {int(np.count_nonzero(status == 1))}; FN candidates: {int(np.count_nonzero(status == 2))}")


if __name__ == "__main__":
    main()
