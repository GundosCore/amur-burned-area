"""Evaluate a burn prediction only on explicitly labelled observable territory."""
import argparse
import hashlib
import json
import math
import sys
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from rasterio.windows import Window

VERSION = "1.0"
REQUIRED_IDS = ("before", "after", "prediction", "valid_mask", "burned", "unburned")


def ratio(a, b):
    return a / b if b else None


def counts(pred, reference, valid):
    tp = int(np.count_nonzero(valid & pred & reference))
    fp = int(np.count_nonzero(valid & pred & ~reference))
    fn = int(np.count_nonzero(valid & ~pred & reference))
    return tp, fp, fn


def metric_dict(tp, fp, fn):
    return dict(TP=tp, FP=fp, FN=fn, precision=ratio(tp, tp + fp),
                recall=ratio(tp, tp + fn), IoU=ratio(tp, tp + fp + fn),
                Dice=ratio(2 * tp, 2 * tp + fp + fn))


def read_config(path):
    c = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(c, dict):
        raise ValueError("config must be a JSON object")
    def required_text(value, key):
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            raise ValueError(f"{key}: expected one nonempty trimmed string")
        return value
    ev = required_text(c["event_id"], "event_id")
    splits = []
    for key in ("train_event_ids", "tune_event_ids"):
        v = c[key]
        if not isinstance(v, list):
            raise ValueError(f"{key}: expected an explicit JSON array")
        entries = [required_text(x, key) for x in v]
        if len(set(entries)) != len(entries):
            raise ValueError(f"{key}: duplicate IDs")
        if ev in entries:
            raise ValueError(f"held-out event {ev!r} is present in {key}")
        splits.append(set(entries))
    if splits[0] & splits[1]:
        raise ValueError("train and tuning sets overlap")
    timeline = [date.fromisoformat(required_text(c[k], k))
                for k in ("before_date", "event_evidence_from", "event_evidence_to", "after_date")]
    if not timeline[0] < timeline[1] <= timeline[2] < timeline[3]:
        raise ValueError("required timeline: before < event_evidence_from <= event_evidence_to < after")
    for k in REQUIRED_IDS:
        required_text(c["ids"][k], f"ids.{k}")
    if c["ids"]["before"] == c["ids"]["after"]:
        raise ValueError("before/after IDs must differ")
    for k in ("reference_evidence", "unburned_evidence", "validity_definition"):
        required_text(c[k], k)
    for k in ("prediction", "valid_mask", "burned", "unburned"):
        required_text(c[k], k)
    for k in ("pred_burned_code", "pred_unburned_code"):
        if type(c[k]) is not int:
            raise ValueError(f"{k}: expected integer")
    if c["pred_burned_code"] == c["pred_unburned_code"]:
        raise ValueError("prediction codes must differ")
    values = c["valid_codes"]
    if not isinstance(values, list) or not values or any(type(x) is not int for x in values):
        raise ValueError("valid_codes: provide one or more integer codes")
    if not isinstance(c["frozen_parameters"], dict) or not c["frozen_parameters"]:
        raise ValueError("frozen_parameters: nonempty JSON object required")
    return c


def polys(path, target_crs):
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or obj.get("type") != "FeatureCollection":
        raise ValueError(f"{path.name}: expected WGS84 GeoJSON FeatureCollection")
    if "crs" in obj:
        raise ValueError(f"{path.name}: export RFC 7946 WGS84 GeoJSON without legacy crs")
    out = []
    for feature in obj["features"]:
        g = feature.get("geometry")
        if not isinstance(g, dict) or g.get("type") not in {"Polygon", "MultiPolygon"}:
            raise ValueError(f"{path.name}: use only non-null polygons")
        out.append(transform_geom("EPSG:4326", target_crs, g))
    if not out:
        raise ValueError(f"{path.name}: no polygons; an evaluated class requires support")
    return out


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda: f.read(1024 * 1024), b""):
            h.update(buf)
    return h.hexdigest()


def run(config_path, out):
    c = read_config(config_path)
    paths = {k: (config_path.parent / c[k]).resolve()
             for k in ("prediction", "valid_mask", "burned", "unburned")}
    if len(set(paths.values())) != len(paths):
        raise ValueError("each input layer must be a distinct file")
    outs = {out / "metrics.json", out / "disagreement.tif"}
    if outs & {*paths.values(), config_path}:
        raise ValueError("output names collide with input files")
    tp = fp = fn = n = b_tot = u_tot = 0
    with rasterio.open(paths["prediction"]) as pred, rasterio.open(paths["valid_mask"]) as qa:
        if "passport" in c:
            pair = json.loads((config_path.parent / c["passport"]).read_text(encoding="utf-8"))
            if (pair["event_id"] != c["event_id"] or not pred.crs or
                    pred.crs.to_epsg() != pair["epsg"] or
                    list(pred.transform)[:6] != pair["affine_row_major"] or
                    pred.shape != (pair["height"], pair["width"])):
                raise ValueError("prediction grid or event differs from passport")
            for phase in ("before", "after"):
                day = pair["folders"][phase]
                if (day != c[phase + "_date"].replace("-", "") or
                        pair["scenes"][day]["stac_id"] != c["ids"][phase]):
                    raise ValueError("scene differs from evaluation config")
        if "prediction_pixels_sha256" in c:
            digest = hashlib.sha256()
            for row in range(0, pred.height, 256):
                stripe = Window(0, row, pred.width, min(256, pred.height-row))
                digest.update(pred.read(1, window=stripe).tobytes())
            if digest.hexdigest() != c["prediction_pixels_sha256"]:
                raise ValueError("prediction pixels differ from the frozen experiment")
        if not pred.crs or not pred.crs.is_projected:
            raise ValueError("prediction must be on a projected metric grid; geographic degrees are not area")
        unit, factor = pred.crs.linear_units_factor
        if unit.lower() not in {"m", "meter", "metre", "meters", "metres"} or not math.isclose(factor, 1):
            raise ValueError("CRS linear units must be meters")
        if (pred.crs, pred.transform, pred.width, pred.height) != (qa.crs, qa.transform, qa.width, qa.height):
            raise ValueError("prediction and validity grids must match exactly: CRS, transform, size")
        if pred.count != 1 or qa.count != 1 or any(np.dtype(ds.dtypes[0]).kind not in "biu" for ds in (pred, qa)):
            raise ValueError("integer single-band prediction and validity rasters required")
        p0, p1 = c["pred_unburned_code"], c["pred_burned_code"]
        if pred.nodata in (p0, p1) or qa.nodata in c["valid_codes"]:
            raise ValueError("declared codes collide with native NoData")
        for ds, codes in ((pred, (p0, p1)), (qa, c["valid_codes"])):
            bounds = np.iinfo(ds.dtypes[0])
            if any(not bounds.min <= code <= bounds.max for code in codes):
                raise ValueError("configured codes fall outside raster dtype")
        burned = polys(paths["burned"], pred.crs)
        unburned = polys(paths["unburned"], pred.crs)
        area_m2 = abs(pred.transform.a * pred.transform.e - pred.transform.b * pred.transform.d)
        if not math.isfinite(area_m2) or area_m2 <= 0:
            raise ValueError("grid has invalid pixel area")
        raster_inputs = {k: [{"name": Path(f).name, "sha256": sha(f)} for f in sorted(ds.files)]
                         for k, ds in (("prediction", pred), ("valid_mask", qa))}
        profile = dict(driver="GTiff", width=pred.width, height=pred.height, count=1,
                       dtype="uint8", transform=pred.transform, crs=pred.crs, nodata=255,
                       tiled=True, blockxsize=256, blockysize=256, compress="deflate")
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            tmp = Path(tmp)
            with rasterio.open(tmp / "disagreement.tif", "w", **profile) as ds:
                ds.update_tags(codes="0=agreement,1=FP candidate,2=FN candidate,255=not evaluated")
                for row in range(0, pred.height, 1024):
                    for col in range(0, pred.width, 1024):
                        w = Window(col, row, min(1024, pred.width-col), min(1024, pred.height-row))
                        transform = pred.window_transform(w)
                        shape = (w.height, w.width)
                        b, u = (rasterize(layer, out_shape=shape, transform=transform, fill=0,
                                          default_value=1, all_touched=False, dtype="uint8",
                                          skip_invalid=False).astype(bool) for layer in (burned, unburned))
                        if np.any(b & u):
                            raise ValueError("burned and unburned labels overlap on evaluation grid")
                        x, v = pred.read(1, window=w, masked=True), qa.read(1, window=w, masked=True)
                        usable = (~np.ma.getmaskarray(x) & ~np.ma.getmaskarray(v)
                                  & np.isin(v.data, c["valid_codes"]))
                        eligible = usable & (b | u)
                        if np.any(eligible & ~np.isin(x.data, (p0, p1))):
                            raise ValueError("unknown prediction code on evaluation footprint")
                        observed = x.data == p1
                        t, f, m = counts(observed, b, eligible)
                        tp += t
                        fp += f
                        fn += m
                        n += int(np.count_nonzero(eligible))
                        b_tot += int(np.count_nonzero(eligible & b))
                        u_tot += int(np.count_nonzero(eligible & u))
                        disc = np.full(shape, 255, dtype=np.uint8)
                        disc[eligible] = 0
                        disc[eligible & observed & u] = 1
                        disc[eligible & ~observed & b] = 2
                        ds.write(disc, indexes=1, window=w)
            if not n:
                raise ValueError("no evaluable pixels after projection, labels and validity filtering")
            out_data = {
                "schema_version": VERSION,
                "software": {"numpy": np.__version__, "rasterio": rasterio.__version__,
                             "gdal": rasterio.__gdal_version__},
                "config_sha256": sha(config_path),
                "input_sha256": {k: sha(v) for k, v in paths.items()},
                "raster_files": raster_inputs,
                "config": c,
                "grid": {"crs": pred.crs.to_string(), "width": pred.width, "height": pred.height,
                         "affine": list(pred.transform)[:6], "pixel_area_m2": area_m2,
                         "area_method": "projected-grid affine determinant; UTM is not equal-area",
                         "polygon_boundary": "GDAL rasterize: all_touched=False; pixel-center convention"},
                "evaluation": {"pixels": n, "burned_reference_pixels": b_tot,
                               "unburned_reference_pixels": u_tot, "area_ha": n * area_m2 / 10000,
                               "excluded_grid_pixels": pred.width * pred.height - n},
                "metrics": metric_dict(tp, fp, fn),
                "disagreement_codes": {"0": "agreement", "1": "FP candidate", "2": "FN candidate",
                                       "255": "not evaluated"},
                "interpretation": "Counts are relative to curated labels; pixel discrepancies are not verified field examples.",
            }
            (tmp / "metrics.json").write_text(json.dumps(out_data, ensure_ascii=False, indent=2,
                                                              sort_keys=True, allow_nan=False) + "\n",
                                              encoding="utf-8")
            for name in ("disagreement.tif", "metrics.json"):
                (tmp / name).replace(out / name)
    return out_data["metrics"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run(args.config.resolve(), args.out.resolve())
    except (OSError, KeyError, AttributeError, TypeError, ValueError, rasterio.errors.RasterioError) as e:
        print(f"evaluation blocked: {e}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

