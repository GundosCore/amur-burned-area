"""Draw the team prediction, seasonal outline and manual review point IDs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from rasterio.features import rasterize
from rasterio.warp import transform

from evaluator import polys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("after", "prediction", "reference", "points", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    a = p.parse_args()
    with rasterio.open(a.prediction) as ds, rasterio.open(a.after) as after:
        if (ds.crs, ds.transform, ds.shape) != (after.crs, after.transform, after.shape):
            p.error("RGB and prediction grids differ")
        pred = ds.read(1, masked=True)
        im = np.moveaxis(after.read([1, 2, 3], masked=True).filled(np.nan),0,-1)
        lo, hi = np.nanpercentile(im.reshape(-1,3),[2,98],axis=0)
        rgb = np.nan_to_num(np.clip((im-lo)/np.where(hi>lo,hi-lo,1),0,1))
        ref = rasterize(polys(a.reference, ds.crs),out_shape=ds.shape,transform=ds.transform,
                        all_touched=False,dtype="uint8",skip_invalid=False)
        fig, ax = plt.subplots(figsize=(7,8),layout="constrained")
        ax.imshow(rgb, interpolation="nearest")
        ax.imshow(np.ma.masked_where(np.ma.filled(pred!=1,True),pred),
                  interpolation="nearest", alpha=.55, cmap=ListedColormap(["#ffb000"]), vmin=0,vmax=1)
        ax.contour(ref,levels=[.5],colors=["#70efff"],linewidths=0.8)
        pts=json.loads(a.points.read_text(encoding="utf-8"))
        if pts.get("type")!="FeatureCollection" or not pts.get("features"):
            p.error("points must be a nonempty WGS84 GeoJSON FeatureCollection")
        rows=[]
        for q in pts["features"]:
            lon,lat=q["geometry"]["coordinates"]
            x,y=transform("EPSG:4326",ds.crs,[lon],[lat])
            row,col=ds.index(x[0],y[0])
            if not (0 <= row < ds.height and 0 <= col < ds.width) or pred[row,col]!=1:
                p.error("point must be on a valid burned prediction on team map")
            if ref[row,col]!=0:
                p.error("review point is inside the seasonal outline")
            id_=q["properties"]["id"]
            ax.scatter(col,row,s=95,facecolors="none",edgecolors="white",linewidths=1.5)
            ax.annotate(id_,(col,row), xytext=(-15,9),textcoords="offset points",ha="right",
                        color="white",fontsize=9,bbox={"fc":"#142524","ec":"none","alpha":.8})
            rows.append((id_,row,col,lon,lat))
        ax.set_axis_off()
        ax.set_title("AMUR-2020-SHP39429 • снимок 22 мая 2020 г.\nТочки ручного разбора на общей сетке 20 м")
        ax.legend(handles=[Patch(color="#ffb000",label="прогноз гари"),Patch(color="#70efff",label="сезонный контур")],
                  loc="upper center",bbox_to_anchor=(.5,-.03),ncol=2,frameon=False)
        a.out.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(a.out,dpi=150)
        for row in rows:
            print(*row)


if __name__=="__main__":
    main()
