"""Prepare the Sentinel-2 pair described by docs/01-data/pair.json."""

import argparse
import hashlib
import io
import json
import math
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import fiona
import numpy as np
import rasterio as rio
from rasterio.enums import ColorInterp
from rasterio.features import bounds, geometry_mask
from rasterio.warp import transform_geom
from rasterio.windows import from_bounds

from validate_inputs import validate

RGB = ("B04", "B03", "B02")
BANDS = (*RGB, "B8A", "B12", "SCL")


def check_pair(pair):
    grid = rio.Affine(*pair["affine_row_major"])
    if rio.transform.array_bounds(pair["height"], pair["width"], grid) != tuple(
        pair["bounds_utm"]
    ):
        raise ValueError("Размер и привязка не соответствуют границам окна")
    if (grid.a, grid.b, grid.d, grid.e) != (20, 0, 0, -20):
        raise ValueError("Ожидается сетка 20 м с севером сверху")
    dates = [pair["folders"][side] for side in ("before", "after")]
    if (
        dates != pair["dates"]
        or dates[0] >= dates[1]
        or pair["bands"]["RGB"] != list(RGB)
    ):
        raise ValueError("Проверьте даты, порядок before/after и каналов RGB")
    for date in dates:
        if not date.isdigit() or len(date) != 8:
            raise ValueError("Ожидается дата YYYYMMDD")
        scene = pair["scenes"][date]
        for band in BANDS:
            url = urlsplit(scene.get("assets", {}).get(band) or "")
            if not url.path:
                raise ValueError(
                    f"{date} {band}: отсутствует ссылка на обязательный канал"
                )
            if (
                url.scheme != "https"
                or not url.hostname
                or f"_{date}_" not in scene["stac_id"]
                or not url.path.endswith(f"/{scene['stac_id']}/{band}.tif")
            ):
                raise ValueError(f"{date} {band}: ссылка не соответствует сцене")
    return grid


def digest(values):
    return hashlib.sha256(values.tobytes(order="C")).hexdigest()


def reflectance(dn, params):
    # Round once, after applying the product scale and offset.
    result = dn.astype("float64")
    result[dn == params["nodata"]] = np.nan
    return (result * params["scale"] + params["offset"]).astype("float32")


def channels(raw, pair):
    params = pair["raw_dn"]
    h, w = raw["SCL"].shape
    rgb = np.stack(
        [
            reflectance(raw[b], params).reshape(h, 2, w, 2).mean(axis=(1, 3))
            for b in pair["bands"]["RGB"]
        ]
    )
    nir = reflectance(raw["B8A"], params)
    swir = reflectance(raw["B12"], params)
    valid = np.isin(raw["SCL"], pair["valid"]["scl_keep"])
    valid &= np.isfinite(rgb).all(axis=0) & np.isfinite(nir) & np.isfinite(swir)
    return {
        "RGB": rgb,
        "B8A": nir,
        "B12": swir,
        "SCL": raw["SCL"],
        "valid": valid.astype("uint8"),
    }


def intersect(first, second):
    return np.logical_and(first, second).astype("uint8")


USE_PYTHON_HTTP = os.name == "nt"


def fetch_range(url, start, length):
    end = start + length - 1
    request = Request(
        url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    )
    with urlopen(request, timeout=45) as response:
        prefix = f"bytes {start}-{end}/"
        header = response.headers.get("Content-Range", "")
        if (
            response.status != 206
            or not header.startswith(prefix)
            or not header[len(prefix) :].isdigit()
        ):
            raise OSError(
                f"Некорректный ответ HTTP {response.status} на Range {start}-{end}"
            )
        data = response.read(length + 1)
        if len(data) != length:
            raise OSError(f"Получено {len(data)} байт, ожидалось {length}")
        return data, int(header[len(prefix) :])


class RangeFile(io.BufferedIOBase):
    """Read-only COG stream. Only the requested byte ranges pass through Python."""

    def __init__(self, url, header, size):
        self.url, self.header, self.size = url, header, size
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        pos = (0, self.pos, self.size)[whence] + offset
        if pos < 0:
            raise OSError("Отрицательное смещение в COG")
        self.pos = pos
        return pos

    def read(self, size=-1):
        if size < 0:
            size = self.size - self.pos
        length = min(size, self.size - self.pos)
        if length <= 0:
            return b""
        if self.pos + length <= len(self.header):
            data = self.header[self.pos : self.pos + length]
        else:
            data, total = fetch_range(self.url, self.pos, length)
            if total != self.size:
                raise OSError("Размер COG изменился при чтении")
        self.pos += length
        return data


def python_download(url, pair, factor):
    # Keep remote URLs, TLS and system error messages out of GDAL on Windows.
    header, size = fetch_range(url, 0, 16384)
    asset = Path(urlsplit(url).path)
    filename = f"{asset.parent.name}_{asset.name}"

    def opener(path, mode="rb"):
        if Path(path).name != filename or mode not in ("r", "rb"):
            raise FileNotFoundError(path)
        return RangeFile(url, header, size)

    with (
        rio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"),
        rio.open(filename, opener=opener, driver="GTiff") as src,
    ):
        return read_window(src, pair, factor)


def download(url, pair, factor):
    if USE_PYTHON_HTTP:
        return python_download(url, pair, factor)
    try:
        return gdal_download(url, pair, factor)
    except UnicodeDecodeError:
        return python_download(url, pair, factor)


def gdal_download(url, pair, factor):
    env = rio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        GDAL_HTTP_TIMEOUT="45",
        GDAL_HTTP_CONNECTTIMEOUT="12",
        GDAL_HTTP_MAX_RETRY="0",
        GDAL_HTTP_MULTIRANGE="YES",
        CPL_VSIL_CURL_NON_CACHED="/vsicurl/" + url,
    )
    with env, rio.open(url) as src:
        return read_window(src, pair, factor)


def read_window(src, pair, factor):
    win = from_bounds(*pair["bounds_utm"], transform=src.transform)
    win = win.round_offsets().round_lengths()
    grid = rio.Affine(*pair["affine_row_major"]) * rio.Affine.scale(1 / factor)
    if (
        src.count != 1
        or src.crs != rio.CRS.from_epsg(pair["epsg"])
        or not src.window_transform(win).almost_equals(grid, precision=1e-6)
    ):
        raise ValueError("COG не совпадает с сеткой паспорта")
    return src.read(1, window=win)


def cached(path, expected, shape, dtype, source):
    def matches(arr):
        return arr.shape == shape and arr.dtype == dtype and digest(arr) == expected

    if path.is_file():
        # Validate the known NPY header before trusting any cached shape or dtype.
        header = io.BytesIO()
        np.lib.format.write_array_header_1_0(
            header,
            {
                "descr": np.dtype(dtype).str,
                "fortran_order": False,
                "shape": shape,
            },
        )
        size = math.prod(shape) * np.dtype(dtype).itemsize
        with path.open("rb") as stream:
            if stream.read(header.tell()) == header.getvalue():
                payload = stream.read(size + 1)
                if len(payload) == size:
                    arr = np.frombuffer(payload, dtype=dtype).reshape(shape)
                    if matches(arr):
                        return arr, True
    for attempt in range(3):
        try:
            arr = download(*source)
            if not matches(arr):
                raise OSError(
                    "размер, тип или SHA-256 пикселей не совпадает с эталоном"
                )
            break
        except (rio.errors.RasterioError, OSError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / path.name
        np.save(part, np.ascontiguousarray(arr), allow_pickle=False)
        if not matches(np.load(part, allow_pickle=False)):
            raise OSError("ошибка записи кэша")
        os.replace(part, path)
    return arr, False


def load_windows(pair, hashes, cache):
    def read(item):
        date, band = item
        scene = pair["scenes"][date]
        factor = 2 if band in RGB else 1
        shape = (pair["height"] * factor, pair["width"] * factor)
        dtype = "uint8" if band == "SCL" else "uint16"
        try:
            expected = hashes[scene["stac_id"]][band]
            path = cache / f"{date}_{band}_{expected[:12]}.npy"
            return cached(
                path, expected, shape, dtype, (scene["assets"][band], pair, factor)
            )
        except Exception as exc:
            raise RuntimeError(f"{date} {band}: {exc}") from exc

    tasks = [(date, band) for date in pair["dates"] for band in BANDS]
    raw = {date: {} for date in pair["dates"]}
    reused = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for (date, band), (values, hit) in zip(tasks, pool.map(read, tasks)):
            raw[date][band] = values
            reused += hit
            print(date, band, "кэш" if hit else "загружено", flush=True)
    print(f"Окна COG: загружено {len(tasks) - reused}, из кэша {reused}")
    return raw


def write_layer(path, array, labels, nodata, grid, crs, expected):
    data = array[None] if array.ndim == 2 else array
    if digest(data) != expected:
        raise ValueError(f"{path}: отличаются подготовленные пиксели")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rio.open(
        path,
        "w",
        driver="GTiff",
        count=data.shape[0],
        height=data.shape[1],
        width=data.shape[2],
        dtype=data.dtype,
        crs=crs,
        transform=grid,
        compress="DEFLATE",
        nodata=nodata,
        interleave="band" if path.parent.name == "extent" else "pixel",
    ) as dst:
        dst.write(data)
        dst.descriptions = labels
        if data.shape[0] == 3:
            dst.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
    with rio.open(path) as src:
        if (
            src.transform != grid
            or src.crs != crs
            or src.descriptions != labels
            or src.shape != data.shape[1:]
            or digest(src.read()) != expected
        ):
            raise ValueError(f"{path}: проверка после записи не пройдена")


def save_geojson(path, geometry, name):
    feature = {"type": "Feature", "geometry": geometry, "properties": {"name": name}}
    path.write_text(
        json.dumps({"type": "FeatureCollection", "features": [feature]}),
        encoding="utf-8",
    )


def check_reference(source, pair, expected):
    geom = json.loads(source.read_text(encoding="utf-8"))["features"][0]["geometry"]
    if (
        hashlib.sha256(json.dumps(geom, sort_keys=True).encode()).hexdigest()
        != expected
    ):
        raise ValueError("Контрольная сумма опорной геометрии не совпадает")
    if not np.allclose(bounds(geom), pair["extent"]["bbox_wgs84"], rtol=0, atol=1e-9):
        raise ValueError("Границы опорного контура отличаются от паспорта")

    # Equal-area projection. Subtract interior rings independently of ring orientation.
    def area(ring):
        x, y = np.asarray(ring).T
        return abs(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])) / 20000

    polygons = transform_geom(4326, 6933, geom)["coordinates"]
    hectares = sum(area(p[0]) - sum(map(area, p[1:])) for p in polygons)
    if abs(hectares - pair["reference_area_attribute_ha"]) > 0.01:
        raise ValueError(
            f"Площадь опорного контура отличается от паспорта: {hectares:.4f} га"
        )
    return geom


def rectangle(bbox, step):
    left, bottom, right, top = bbox
    corners = [
        (right, bottom),
        (right, top),
        (left, top),
        (left, bottom),
        (right, bottom),
    ]
    ring = []
    for start, end in pairwise(corners):
        segments = math.ceil(math.dist(start, end) / step)
        ring.extend(np.linspace(start, end, segments, endpoint=False).tolist())
    return {"type": "Polygon", "coordinates": [ring + [ring[0]]]}


def valid_gpkg(path, geom, pair):
    if not path.is_file():
        return False
    try:
        with fiona.open(path, layer="burned_area_2020_topology") as src:
            if len(src) != 1 or src.crs.to_epsg() != 4326:
                return False
            feature = next(iter(src))
            return (
                feature.properties["area"] == pair["reference_area_attribute_ha"]
                and feature.geometry.type == geom["type"]
                and json.dumps(feature.geometry.coordinates)
                == json.dumps(geom["coordinates"])
            )
    except (
        OSError,
        ValueError,
        KeyError,
        AttributeError,
        StopIteration,
        fiona.errors.FionaError,
    ):
        return False


def copy_text(source, target):
    target.write_text(
        source.read_text(encoding="utf-8"), encoding="utf-8", newline="\n"
    )


def aoi_geometry(pair):
    """Фиксируем точность текстового представления рамки, сохраняя исходную сетку."""
    frame = transform_geom(pair["epsg"], 4326, rectangle(pair["bounds_utm"], 200))
    frame["coordinates"] = np.round(frame["coordinates"], 9).tolist()
    return frame


def write_reference(folder, source, geom, pair):
    folder.mkdir(parents=True)
    copy_text(source, folder / "selected_fire.geojson")
    layer = "burned_area_2020_topology"
    schema = {"geometry": "MultiPolygon", "properties": {"area": "float"}}
    path = folder / "selected_fire.gpkg"
    if not valid_gpkg(Path("data/raw/reference/selected_fire.gpkg"), geom, pair):
        with fiona.open(
            path, "w", driver="GPKG", layer=layer, crs="EPSG:4326", schema=schema
        ) as dst:
            dst.write(
                {
                    "geometry": geom,
                    "properties": {"area": pair["reference_area_attribute_ha"]},
                }
            )
        if not valid_gpkg(path, geom, pair):
            raise ValueError("Ошибка проверки GeoPackage")
    save_geojson(folder / "aoi.geojson", aoi_geometry(pair), "aoi")


def prepare(pair_path, extent=False):
    pair = json.loads(pair_path.read_text(encoding="utf-8"))
    grid = check_pair(pair)
    crs = rio.CRS.from_epsg(pair["epsg"])
    hashes = json.loads(pair_path.with_name("pixels.json").read_text(encoding="utf-8"))
    if any(pair[k] != value for k, value in hashes["grid"].items()):
        raise ValueError("Паспорт и эталонные окна имеют разные сетки")
    source = pair_path.parent / "reference/selected_fire.geojson"
    geom = check_reference(source, pair, hashes["geometry"])
    data = Path("data")
    raw = load_windows(pair, hashes["raw"], data / "raw/windows")
    out = data / "processed"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        processed = stage / "processed"
        reference = stage / "raw/reference"
        write_reference(reference, source, geom, pair)

        def save(name, arr, labels, nodata=None):
            write_layer(
                processed / name,
                arr,
                labels,
                nodata,
                grid,
                crs,
                hashes["processed"][name],
            )

        masks = []
        for side in ("before", "after"):
            date = pair["folders"][side]
            layers = channels(raw[date], pair)
            masks.append(layers["valid"])
            for band, arr in layers.items():
                labels = RGB if band == "RGB" else (band,)
                nodata = {"SCL": 0, "valid": None}.get(band, np.nan)
                try:
                    save(f"{side}/{band}.tif", arr, labels, nodata)
                except (OSError, ValueError, rio.errors.RasterioError) as exc:
                    raise ValueError(f"{date} {band}: {exc}") from exc
        common = intersect(*masks)
        save("valid.tif", common, ("valid_both",))
        copy_text(pair_path, processed / "pair.json")
        if extent:
            box = rectangle(pair["extent"]["bbox_wgs84"], 0.0001)
            inside = geometry_mask(
                [transform_geom(4326, crs, box)], common.shape, grid, invert=True
            )
            save_geojson(
                reference / "extent.geojson",
                rectangle(pair["extent"]["bbox_wgs84"], 1),
                "WGS84 extent",
            )
            save("extent/inside.tif", inside.astype("uint8"), ("inside_extent",))
            save("extent/valid.tif", intersect(common, inside), ("valid_extent",))

        count, total = validate(
            processed / "before", processed / "after", processed / "valid.tif"
        )
        if (count, total) != (
            pair["valid"]["window_valid_pixels"],
            pair["valid"]["window_pixels"],
        ):
            raise ValueError(
                f"Число пригодных пикселей отличается от паспорта: {count}/{total}"
            )
        # Publish individual files only after the whole staged set passes validation.
        for path in stage.rglob("*"):
            if path.is_file():
                target = data / path.relative_to(stage)
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.is_file() or target.read_bytes() != path.read_bytes():
                    os.replace(path, target)
    print(f"Пригодные пиксели: {count}/{total} ({count / total:.1%})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, required=True, help="Паспорт пары")
    parser.add_argument(
        "--extent",
        action="store_true",
        help="Дополнительно сохранить маски прямоугольника",
    )
    args = parser.parse_args()
    start = time.perf_counter()
    try:
        prepare(args.pair, args.extent)
    except (
        KeyError,
        ValueError,
        OSError,
        RuntimeError,
        rio.errors.RasterioError,
        fiona.errors.FionaError,
    ) as exc:
        parser.exit(1, f"Ошибка подготовки: {exc}\n")
    print(f"Время подготовки: {time.perf_counter() - start:.2f} с")


if __name__ == "__main__":
    main()
