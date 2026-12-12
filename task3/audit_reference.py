"""Audit seasonal-contour overlap; never infer negatives from absent polygons."""
import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize

from evaluator import polys, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--valid", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--passport", type=Path, required=True)
    parser.add_argument("--extent-mask", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    pair = json.loads(a.passport.read_text(encoding="utf-8"))
    with rasterio.open(a.prediction) as p, rasterio.open(a.valid) as v, rasterio.open(a.extent_mask) as ext:
        if any((p.crs, p.transform, p.shape) != (d.crs, d.transform, d.shape) for d in (v, ext)):
            parser.error("prediction, QA and extent grids do not match")
        if not p.crs or p.crs.to_epsg() != pair["epsg"] or list(p.transform)[:6] != pair["affine_row_major"]:
            parser.error("grid does not match the scene passport")
        if (p.width, p.height) != (pair["width"], pair["height"]):
            parser.error("shape does not match the scene passport")
        pred = p.read(1, masked=True)
        qa = v.read(1, masked=True)
        if not set(np.unique(pred.compressed())).issubset({0, 1}):
            parser.error("unknown non-NoData prediction code")
        if not set(np.unique(qa.compressed())).issubset({0, 1}):
            parser.error("unknown validity code")
        valid = (~np.ma.getmaskarray(pred) & ~np.ma.getmaskarray(qa) & (qa.data == 1))
        burned = (pred.data == 1)
        def raster(gs):
            return rasterize(gs, out_shape=p.shape, transform=p.transform, all_touched=False,
                             dtype="uint8", skip_invalid=False).astype(bool)

        ref = raster(polys(a.reference, p.crs))
        ext_values = ext.read(1, masked=True)
        if not set(np.unique(ext_values.compressed())).issubset({0, 1}):
            parser.error("unknown extent code")
        bbox = np.ma.filled(ext_values == 1, False)
        if np.count_nonzero(bbox) != pair["extent"]["count"]:
            parser.error("extent coverage does not match passport")
        f = abs(p.transform.a*p.transform.e-p.transform.b*p.transform.d)/10000

        def summary(area):
            assessed = area & valid
            inside = assessed & ref
            outside = assessed & ~ref
            n = int(np.count_nonzero(assessed))
            ni = int(np.count_nonzero(inside))
            hit = int(np.count_nonzero(inside & burned))
            missed = ni-hit
            no_ref = int(np.count_nonzero(outside & burned))
            return {
                "eligible_pixels": n,
                "eligible_grid_ha": round(n*f, 6),
                "reference_pixels_inside_eligible": ni,
                "predicted_burn_pixels_inside_reference": hit,
                "no_burn_prediction_inside_reference_pixels": missed,
                "predicted_burn_pixels_outside_reference_unknown": no_ref,
                "all_predicted_burn_pixels": hit+no_ref,
                "all_predicted_burn_grid_ha": round((hit+no_ref)*f,6),
                "fraction_of_eligible_reference_detected": hit/ni if ni else None,
            }
        result = {
            "event_id":pair["event_id"], "scenes":{k:x["stac_id"] for k,x in pair["scenes"].items()},
            "grid":{"crs":p.crs.to_string(),"boundary":"pixel center (all_touched=False)","pixel_ha":f},
            "software":{"numpy":np.__version__,"rasterio":rasterio.__version__},
            "sha256":{k:sha(getattr(a,k)) for k in ("prediction","valid","reference","passport","extent_mask")},
            "full_window":summary(np.ones(p.shape, dtype=bool)),
            "passport_bbox":summary(bbox),
            "precision":None, "IoU":None,
            "note":"Seasonal outline is a proxy. Outside outline means unknown, not verified negative. This report is not a classified accuracy result.",
        }
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+"\n",
                     encoding="utf-8")
    print(json.dumps(result,sort_keys=True,ensure_ascii=False))


if __name__ == "__main__":
    main()
