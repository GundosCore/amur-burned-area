"""Второй эксперимент: Random Forest против порога dNBR на одинаковой области оценки.

События разработки — другие гари Greenpeace на тайле 52UEV (17 апреля и 5 мая 2020).
Архаринский пожар — только контроль (test): на нём ничего не обучается и не подбирается.

    select-events  кандидаты из слоя Greenpeace, окна не ближе 5 км от контрольного участка
    fetch          окна B04, B8A, B12, SCL обеих дат для кандидатов
    check-events   проверка «гарь появилась между датами», группы без пересечений, split.csv
    run            обучение RF, сравнение с dNBR на validation и на Архаре, MLflow, mask_rf.tif
    replay         повтор прогноза RF по run id и сверка отпечатка маски
"""

import argparse
import csv
import hashlib
import io
import json
import shlex
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds, transform_geom
from rasterio.windows import from_bounds

from burn_mask import (BACKGROUND, BURNED, DEFAULT_THRESHOLD, NO_ESTIMATE, REPO, THRESHOLD_SOURCE,
                       check_output, connect_mlflow, git_commit, mask_fingerprint, nbr, predict,
                       sha256, verify_output)

DOCS = REPO / "docs/02-model"
EVENTS = DOCS / "dev_events.geojson"
SPLIT = DOCS / "split.csv"
COMPARISON = REPO / "reports/task3/rf-experiment.json"
CACHE = REPO / "data/raw/dev"
QUICKLOOKS = REPO / "data/processed/dev_quicklooks"
COGS = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/52/U/EV/2020"
# Сцены тайла 52UEV версии обработки 02.14 (смещение 0). Облачность тайла по STAC:
# 17.04 — 2,3% (S2A, R003, 29% тайла без данных), 05.05 — 4,4% (S2B, R046), 22.05 — 30% (S2B, R003).
DATES = {
    "20200417": f"{COGS}/4/S2A_52UEV_20200417_0_L2A",
    "20200505": f"{COGS}/5/S2B_52UEV_20200505_0_L2A",
    "20200522": f"{COGS}/5/S2B_52UEV_20200522_0_L2A",
}
TEST_PAIR = ("20200505", "20200522")   # Архара — только итоговая проверка
DEV_PAIR = ("20200417", "20200505")
# Порядок проверки события: сначала пара контроля (результат отбраковки сохраняется в split.csv),
# затем пара разработки. Событие идёт в обучение только с DEV_PAIR.
PAIRS = (TEST_PAIR, DEV_PAIR)
SIDES = ("before", "after")
EPSG = 32652
PIXEL = 20
TEST_ID = "AMUR-2020-SHP39429"
TEST_WINDOW_UTM = (582200, 5474200, 592440, 5486480)   # окно задачи №1
EXCLUSION_M = 5000         # окно события вместе с фоном не ближе 5 км к контрольному окну
MIN_AREA_HA, MAX_CANDIDATES = 300, 40
BUFFER_M = 1500            # окно события = охват контура + 1,5 км фона
NEGATIVE_GAP_M = 300       # «не гарь» не ближе 300 м к любому контуру Greenpeace
# Проверка «гарь появилась между датами пары» (зафиксирована до обучения):
# контраст = медиана NBR фона − медиана NBR контура.
MAX_CONTRAST_BEFORE = 0.10   # на первую дату контур ещё не темнее фона
MIN_CONTRAST_GAIN = 0.15     # ко второй дате контур потемнел относительно фона
MIN_VALID_SHARE = 0.7        # доля пригодных пикселей контура в обе даты
SAMPLES_POSITIVE = 3000      # на событие
SAMPLES_PER_SURFACE = 1000   # «не гарь» на событие из каждой трети фона по NDVI второй даты
# Весной SCL почти весь фон относит к классу 5, поэтому тип поверхности задаётся зелёностью:
# фон каждого события делится на трети по NDVI второй даты, из каждой трети — поровну.
SURFACES = {1: "низкий NDVI: открытый грунт, сухая трава", 2: "средний NDVI",
            3: "высокий NDVI: зеленеющая растительность"}
SCL_KEEP = (4, 5)
SEED = 2020
RF_GRID = [{"max_depth": depth, "min_samples_leaf": leaf}
           for depth in (8, 16, None) for leaf in (5, 50)]
RF_FIXED = {"n_estimators": 300, "max_features": "sqrt", "random_state": SEED, "n_jobs": -1}
FEATURES = ("B04_before", "B8A_before", "B12_before", "B04_after", "B8A_after", "B12_after",
            "NBR_before", "NBR_after", "dNBR", "NDVI_before", "NDVI_after", "dNDVI",
            "dB04", "dB8A", "dB12")
EXPERIMENT = "burn-mask-compare"


# --- чтение облачных GeoTIFF (COG) диапазонами байтов через Python -------------
# На Windows GDAL падает на декодировании системных сообщений при чтении URL,
# поэтому байты запрашивает urllib, а rasterio читает их как файл (как в задаче №1).

def fetch_range(url: str, start: int, length: int) -> tuple[bytes, int]:
    end = start + length - 1
    request = Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=25) as response:
                if response.status != 206:
                    raise OSError(f"{url}: HTTP {response.status} вместо 206")
                interval, _, total = response.headers.get("Content-Range", "").partition("/")
                if interval != f"bytes {start}-{end}" or not total.isdigit() or int(total) <= end:
                    raise OSError(f"{url}: некорректный диапазон ответа")
                data = response.read()
            if len(data) != length:
                raise OSError(f"{url}: получено {len(data)} байт из {length}")
            return data, int(total)
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


class RangeFile(io.RawIOBase):
    def __init__(self, url: str, size: int, head: bytes):
        self.url, self.size, self.head, self.pos = url, size, head, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def read(self, size=-1):
        size = self.size - self.pos if size < 0 else min(size, self.size - self.pos)
        if size <= 0:
            return b""
        end = self.pos + size
        data = (self.head[self.pos:end] if end <= len(self.head)
                else fetch_range(self.url, self.pos, size)[0])
        self.pos = end
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def read_cog(url: str, bounds_utm=None):
    """Окно COG по границам в UTM; без границ — только привязка всего файла."""
    name = url.rsplit("/", 2)[-2] + "_" + url.rsplit("/", 1)[-1]
    # Полный размер есть в Content-Range первого блока. Отдельный HEAD не нужен.
    head, size = fetch_range(url, 0, 65536)

    def opener(path, mode="rb"):
        if Path(path).name != name or mode not in ("r", "rb"):
            raise FileNotFoundError(path)
        return RangeFile(url, size, head)   # rasterio может открыть файл несколько раз

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), \
            rasterio.open(name, opener=opener, driver="GTiff") as src:
        if src.crs.to_epsg() != EPSG:
            raise ValueError(f"{url}: ожидается EPSG:{EPSG}")
        if bounds_utm is None:
            return tuple(src.bounds)
        window = from_bounds(*bounds_utm, transform=src.transform).round_offsets().round_lengths()
        return src.read(1, window=window, boundless=True, fill_value=0)


def to_reflectance(dn):
    """Как в задаче №1: baseline 02.14, DN 0 — NoData, отражение = DN × 0,0001 (float32)."""
    result = dn.astype("float64")
    result[dn == 0] = np.nan
    return (result * 1e-4).astype("float32")


# --- признаки ---------------------------------------------------------------------

def features(before: dict, after: dict) -> np.ndarray:
    """before/after: B04, B8A, B12 (отражение). Результат — (пиксели, len(FEATURES)) float32."""
    b, a = ({k: np.asarray(v, dtype="float64").ravel() for k, v in side.items()}
            for side in (before, after))
    nbr_b, nbr_a = nbr(b["B8A"], b["B12"]), nbr(a["B8A"], a["B12"])
    ndvi_b, ndvi_a = nbr(b["B8A"], b["B04"]), nbr(a["B8A"], a["B04"])
    columns = [b["B04"], b["B8A"], b["B12"], a["B04"], a["B8A"], a["B12"],
               nbr_b, nbr_a, nbr_b - nbr_a, ndvi_b, ndvi_a, ndvi_b - ndvi_a,
               b["B04"] - a["B04"], b["B8A"] - a["B8A"], b["B12"] - a["B12"]]
    return np.column_stack(columns).astype("float32")


# --- выбор и загрузка событий -----------------------------------------------------

def snap(bounds, step=PIXEL):
    left, bottom, right, top = bounds
    return (int(np.floor(left / step) * step), int(np.floor(bottom / step) * step),
            int(np.ceil(right / step) * step), int(np.ceil(top / step) * step))


def boxes_overlap(a, b, gap=0) -> bool:
    return not (a[2] + gap <= b[0] or b[2] + gap <= a[0] or a[3] + gap <= b[1] or b[3] + gap <= a[1])


def utm_bbox(geometry: dict):
    geom = transform_geom("EPSG:4326", f"EPSG:{EPSG}", geometry)
    polygons = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    coords = np.array([xy for polygon in polygons for ring in polygon for xy in ring])
    return (*coords.min(axis=0), *coords.max(axis=0))


def select_events(layer: Path, out: Path) -> dict:
    import fiona
    tile = read_cog(f"{DATES[TEST_PAIR[0]]}/B8A.tif")
    candidates = []
    with fiona.open(layer) as src:
        for feature in src.filter(bbox=transform_bounds(f"EPSG:{EPSG}", "EPSG:4326", *tile)):
            area = float(feature["properties"]["area"])
            if area < MIN_AREA_HA:
                continue
            geometry = feature["geometry"].__geo_interface__
            box = utm_bbox(geometry)
            window = snap((box[0] - BUFFER_M, box[1] - BUFFER_M, box[2] + BUFFER_M, box[3] + BUFFER_M))
            inside_tile = (window[0] >= tile[0] and window[1] >= tile[1]
                           and window[2] <= tile[2] and window[3] <= tile[3])
            if inside_tile and not boxes_overlap(window, TEST_WINDOW_UTM, EXCLUSION_M):
                candidates.append((area, int(feature.id), geometry, window))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    chosen = candidates[:MAX_CANDIDATES]
    chosen_ids = {fid for _, fid, _, _ in chosen}
    context, seen = [], set()
    with fiona.open(layer) as src:
        for *_, window in chosen:
            for feature in src.filter(bbox=transform_bounds(f"EPSG:{EPSG}", "EPSG:4326", *window)):
                fid = int(feature.id)
                if fid not in chosen_ids and fid not in seen:
                    seen.add(fid)
                    context.append({"type": "Feature", "geometry": feature["geometry"].__geo_interface__,
                                    "properties": {"fid": fid, "role": "context",
                                                   "area_ha": round(float(feature["properties"]["area"]), 4)}})
    events = [{"type": "Feature", "geometry": geometry,
               "properties": {"event_id": f"GP2020-{fid}", "fid": fid, "area_ha": round(area, 4),
                              "role": "event", "window_utm": list(window)}}
              for area, fid, geometry, window in chosen]
    collection = {"type": "FeatureCollection", "name": "dev_events",
                  "selection": {"layer": layer.name, "record_id": "отсчёт записей с нуля (fid)",
                                "tile": "52UEV", "epsg": EPSG, "min_area_ha": MIN_AREA_HA,
                                "max_candidates": MAX_CANDIDATES, "window_buffer_m": BUFFER_M,
                                "exclusion_m_from_test_window": EXCLUSION_M,
                                "test_window_utm": list(TEST_WINDOW_UTM),
                                "candidates_total": len(candidates),
                                "attribution": "Участники проекта по картографированию пожаров "
                                               "© Greenpeace 2020, CC BY-SA 2.0"},
                  "features": events + context}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(collection, ensure_ascii=False) + "\n", encoding="utf-8")
    return collection


def load_events(path: Path = EVENTS):
    data = json.loads(path.read_text(encoding="utf-8"))
    events = [f for f in data["features"] if f["properties"]["role"] == "event"]
    contours = [transform_geom("EPSG:4326", f"EPSG:{EPSG}", f["geometry"]) for f in data["features"]]
    return events, contours


def cache_path(cache: Path, event_id: str, date: str) -> Path:
    return cache / event_id / f"{date}.npz"


def fetch_event(event_id: str, date: str, window: list, path: Path) -> str:
    raw = {band: read_cog(f"{DATES[date]}/{band}.tif", window) for band in ("B04", "B8A", "B12", "SCL")}
    h, w = raw["SCL"].shape
    arrays = {"B04": to_reflectance(raw["B04"]).reshape(h, 2, w, 2).mean(axis=(1, 3)),  # 10 → 20 м
              "B8A": to_reflectance(raw["B8A"]), "B12": to_reflectance(raw["B12"]), "SCL": raw["SCL"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".part.npz")
    np.savez_compressed(tmp, window=np.array(window), **arrays)
    tmp.replace(path)
    return f"{event_id} {date}: загружено {w}×{h}"


def fetch(events_path: Path = EVENTS, cache: Path = CACHE, workers: int = 8,
          selected_only: bool = False) -> None:
    """Окна событий параллельно в отдельных процессах (потоки rasterio с opener ненадёжны)."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    events, _ = load_events(events_path)
    if selected_only:
        rows = read_split()
        validate_split(rows, events)
        selected = {row["event_id"] for row in rows if row["split"] in ("train", "validation")}
        events = [event for event in events if event["properties"]["event_id"] in selected]
    todo = [(e["properties"]["event_id"], date, e["properties"]["window_utm"],
             cache_path(cache, e["properties"]["event_id"], date))
            for e in events for date in (DEV_PAIR if selected_only else DATES)]
    todo = [job for job in todo if not job[3].is_file()]
    print(f"Событий: {len(events)}, загрузить: {len(todo)}")
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(fetch_event, *job) for job in todo]
        for number, future in enumerate(as_completed(futures), 1):
            print(f"[{number}/{len(todo)}] {future.result()}", flush=True)


# --- проверка событий и разбиение -------------------------------------------------

def background_masks(any_burn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Локальный фон для исходного отбора событий и проверяемый фон для выборок."""
    from scipy.ndimage import distance_transform_edt
    local = distance_transform_edt(~any_burn) * PIXEL >= NEGATIVE_GAP_M
    # За границей окна каталог контуров может быть неполным. В выборку
    # включаем только центры, у которых весь радиус проверки лежит в окне.
    margin = (NEGATIVE_GAP_M + PIXEL - 1) // PIXEL
    safe = local.copy()
    if margin:
        safe[:margin, :] = safe[-margin:, :] = False
        safe[:, :margin] = safe[:, -margin:] = False
    return local, safe


def event_layers(event: dict, contours: list, pair=TEST_PAIR, cache: Path = CACHE) -> dict:
    """Пригодность, контур события, кандидаты «не гарь» на сетке окна события для пары дат."""
    props = event["properties"]
    data = {}
    for side, date in zip(SIDES, pair):
        with np.load(cache_path(cache, props["event_id"], date)) as stored:
            if not np.array_equal(stored["window"], props["window_utm"]):
                raise ValueError(f"{props['event_id']} {date}: границы окна в кэше изменились")
            data["window"] = stored["window"]
            data.update({f"{side}_{key}": stored[key] for key in ("B04", "B8A", "B12", "SCL")})
    left, bottom, right, top = data["window"]
    shape = data["before_SCL"].shape
    transform = from_origin(left, top, PIXEL, PIXEL)
    own = rasterize([transform_geom("EPSG:4326", f"EPSG:{EPSG}", event["geometry"])],
                    out_shape=shape, transform=transform) == 1
    any_burn = rasterize(contours, out_shape=shape, transform=transform) == 1
    screening, far = background_masks(any_burn)
    valid = np.ones(shape, dtype=bool)
    for side in SIDES:
        valid &= np.isin(data[f"{side}_SCL"], SCL_KEEP)
        for band in ("B04", "B8A", "B12"):
            valid &= np.isfinite(data[f"{side}_{band}"])
    return {"data": data, "own": own, "far": far, "screening": screening,
            "any_burn": any_burn, "valid": valid, "transform": transform}


def human_date(date: str) -> str:
    months = {"04": "апреля", "05": "мая"}
    return f"{int(date[6:])} {months.get(date[4:6], date[4:6])}"


def check_event(layers: dict, pair=TEST_PAIR) -> dict:
    # Сохраняем зафиксированный до обучения критерий выбора дат и групп.
    data, own, far, valid = layers["data"], layers["own"], layers["screening"], layers["valid"]
    share = float((own & valid).sum() / max(own.sum(), 1))
    result = {"valid_share": round(share, 4), "positive_px": int((own & valid).sum()),
              "negative_px": int((far & valid).sum())}
    if share < MIN_VALID_SHARE or not (far & valid).any():
        return {**result, "check": f"исключено: пригодно {share:.0%} контура"}
    for side in SIDES:
        value = nbr(data[f"{side}_B8A"], data[f"{side}_B12"])
        result[f"contrast_{side}"] = round(float(np.median(value[far & valid]) -
                                                 np.median(value[own & valid])), 4)
    gain = result["contrast_after"] - result["contrast_before"]
    if result["contrast_before"] > MAX_CONTRAST_BEFORE:
        return {**result, "check": f"исключено: контур темнее фона уже {human_date(pair[0])}"}
    if gain < MIN_CONTRAST_GAIN:
        return {**result, "check": f"исключено: потемнение к {human_date(pair[1])} "
                                   f"{gain:.2f} < {MIN_CONTRAST_GAIN}"}
    return {**result, "check": "прошло"}


def group_windows(windows: dict) -> dict:
    """Группы событий с пересекающимися окнами: группа целиком идёт в train или validation."""
    parent = {key: key for key in windows}

    def root(key):
        while parent[key] != key:
            key = parent[key]
        return key

    keys = sorted(windows)
    for i, first in enumerate(keys):
        for second in keys[i + 1:]:
            if boxes_overlap(windows[first], windows[second]):
                parent[root(second)] = root(first)
    groups = {}
    for key in keys:
        groups.setdefault(root(key), []).append(key)
    return {min(members): members for members in groups.values()}


def split_of(group_id: str) -> str:
    return "validation" if int(hashlib.sha256(group_id.encode()).hexdigest(), 16) % 3 == 0 else "train"


# Правило разбиения групп: "hash" — по хэшу ID группы; "largest_train" — группа с наибольшей
# площадью контуров в train, остальные в validation. Выбирается до обучения, по размерам, не по метрикам.
SPLIT_RULE = "largest_train"


def assign_splits(groups: dict, areas: dict, rule: str = SPLIT_RULE) -> dict:
    if rule == "hash":
        return {group: split_of(group) for group in groups}
    if rule == "largest_train":
        largest = max(groups, key=lambda g: (sum(areas[m] for m in groups[g]), g))
        return {group: "train" if group == largest else "validation" for group in groups}
    raise ValueError(f"неизвестное правило разбиения {rule}")


def quicklook(layers: dict, out: Path) -> None:
    """До | после в ложных цветах (R=B12, G=B8A, B=B04), контур события жёлтым."""
    from scipy.ndimage import binary_erosion
    data, own = layers["data"], layers["own"]
    edge = own & ~binary_erosion(own)
    panels = []
    for side in SIDES:
        rgb = np.stack([data[f"{side}_{band}"] for band in ("B12", "B8A", "B04")])
        image = np.round(255 * np.clip(np.nan_to_num(rgb) / 0.4, 0, 1) ** 0.8).astype("uint8")
        image[:, edge] = np.array([255, 255, 0], dtype="uint8")[:, None]
        panels.append(image)
    gap = np.full((3, own.shape[0], 8), 255, dtype="uint8")
    image = np.concatenate([panels[0], gap, panels[1]], axis=2)
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out, "w", driver="PNG", width=image.shape[2], height=image.shape[1],
                       count=3, dtype="uint8") as dst:
        dst.write(image)


def check_events(events_path: Path = EVENTS, cache: Path = CACHE, out: Path = SPLIT,
                 quicklooks: Path | None = QUICKLOOKS) -> list[dict]:
    events, contours = load_events(events_path)
    rows = {}
    for event in events:
        props = event["properties"]
        failures = []
        for pair in PAIRS:
            layers = event_layers(event, contours, pair, cache)
            result = check_event(layers, pair)
            if pair == TEST_PAIR:
                may_check = result["check"]
            if result["check"] == "прошло":
                break
            failures.append(f"{pair[0][4:]}→{pair[1][4:]}: {result['check'].removeprefix('исключено: ')}")
        else:
            layers = event_layers(event, contours, TEST_PAIR, cache)
            result = {**check_event(layers), "check": "исключено; " + "; ".join(failures)}
            pair = TEST_PAIR
        result.update(before_date=pair[0], after_date=pair[1], may_check=may_check)
        if quicklooks:
            quicklook(layers, quicklooks / f"{props['event_id']}_{pair[0]}_{pair[1]}.png")
        box = utm_bbox(event["geometry"])
        lon, lat = transform_geom(f"EPSG:{EPSG}", "EPSG:4326", {
            "type": "Point", "coordinates": ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)})["coordinates"]
        rows[props["event_id"]] = {"event_id": props["event_id"], "greenpeace_fid": props["fid"],
                                   "area_ha": props["area_ha"], "center_lon": round(lon, 6),
                                   "center_lat": round(lat, 6),
                                   "window_utm": " ".join(map(str, props["window_utm"])), **result}
    passed = {key: tuple(json.loads("[" + row["window_utm"].replace(" ", ",") + "]"))
              for key, row in rows.items() if row["check"] == "прошло"}
    groups = group_windows(passed)
    splits = assign_splits(groups, {key: float(row["area_ha"]) for key, row in rows.items()})
    for group_id, members in groups.items():
        for key in members:
            rows[key].update(group=group_id, split=splits[group_id], split_rule=SPLIT_RULE)
    for row in rows.values():
        row.setdefault("group", "")
        row.setdefault("split", "excluded")
    test = {"event_id": TEST_ID, "greenpeace_fid": 39429, "area_ha": 2725.2646,
            "center_lon": 130.205155, "center_lat": 49.468276,
            "before_date": TEST_PAIR[0], "after_date": TEST_PAIR[1],
            "window_utm": " ".join(map(str, TEST_WINDOW_UTM)), "group": TEST_ID, "split": "test",
            "check": "контрольная территория задачи №1, не используется в обучении и подборе"}
    table = sorted(rows.values(), key=lambda r: ({"train": 0, "validation": 1, "excluded": 2}[r["split"]],
                                                 r["event_id"])) + [test]
    columns = ["event_id", "split", "group", "before_date", "after_date", "greenpeace_fid", "area_ha",
               "center_lon", "center_lat", "window_utm", "split_rule", "check", "contrast_before", "contrast_after", "valid_share",
               "positive_px", "negative_px", "may_check"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(table)
    return table


def read_split(path: Path = SPLIT) -> list[dict]:
    with open(path, encoding="utf-8") as file:
        return list(csv.DictReader(file))


def validate_split(rows, events):
    """Сверить состав выборок с геометрией событий до чтения снимков."""
    catalog = {e["properties"]["event_id"]: e["properties"] for e in events}
    by_id = {row["event_id"]: row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != set(catalog) | {TEST_ID} or TEST_ID in catalog:
        raise ValueError("Состав событий в разбиении не совпадает с каталогом")
    selected = {}
    for key, row in by_id.items():
        window = tuple(map(int, row["window_utm"].split()))
        dates = row["before_date"], row["after_date"]
        if key == TEST_ID:
            if row["split"] != "test" or window != TEST_WINDOW_UTM or dates != TEST_PAIR:
                raise ValueError("Архара должна оставаться контрольным участком 5–22 мая")
            continue
        if window != tuple(catalog[key]["window_utm"]) or boxes_overlap(window, TEST_WINDOW_UTM, EXCLUSION_M):
            raise ValueError(f"{key}: проверьте границы окна и отступ от Архары")
        if row["split"] == "excluded":
            continue
        if row["split"] not in ("train", "validation") or dates != DEV_PAIR or row["check"] != "прошло":
            raise ValueError(f"{key}: неверная выборка, статус или даты")
        selected[key] = window
    groups = group_windows(selected)
    if len(groups) < 2:
        raise ValueError("Нужны раздельные группы для обучения и валидации")
    splits = assign_splits(groups, {key: float(catalog[key]["area_ha"]) for key in selected})
    for group, members in groups.items():
        for key in members:
            row = by_id[key]
            if (row["group"], row["split"], row["split_rule"]) != (group, splits[group], SPLIT_RULE):
                raise ValueError(f"{key}: нарушено правило разбиения целыми группами")


# --- выборка, обучение, оценка ----------------------------------------------------

def sample_event(event: dict, contours: list, pair=TEST_PAIR, cache: Path = CACHE) -> dict:
    layers = event_layers(event, contours, pair, cache)
    data, valid = layers["data"], layers["valid"]
    rng = np.random.default_rng(int(hashlib.sha256(event["properties"]["event_id"].encode())
                                    .hexdigest()[:8], 16))
    picks, labels, surfaces = [], [], []
    positive = np.flatnonzero((layers["own"] & valid).ravel())
    chosen = rng.choice(positive, min(SAMPLES_POSITIVE, positive.size), replace=False)
    picks.append(chosen), labels.append(np.ones(chosen.size, "uint8")), surfaces.append(np.zeros(chosen.size, "uint8"))
    background = np.flatnonzero((layers["far"] & valid).ravel())
    if not background.size:
        raise ValueError(f"{event['properties']['event_id']}: нет фона с полным отступом от границ")
    ndvi = nbr(data["after_B8A"].ravel()[background], data["after_B04"].ravel()[background])
    edges = np.quantile(ndvi, [1 / 3, 2 / 3])
    tercile = 1 + np.searchsorted(edges, ndvi, side="right")
    for code in SURFACES:
        pool = background[tercile == code]
        chosen = rng.choice(pool, min(SAMPLES_PER_SURFACE, pool.size), replace=False)
        picks.append(chosen), labels.append(np.zeros(chosen.size, "uint8"))
        surfaces.append(np.full(chosen.size, code, "uint8"))
    index = np.concatenate(picks)
    rows, cols = np.unravel_index(index, valid.shape)
    left, _, _, top = data["window"]
    x = left + (cols + 0.5) * PIXEL
    y = top - (rows + 0.5) * PIXEL
    sides = [{band: data[f"{side}_{band}"].ravel()[index] for band in ("B04", "B8A", "B12")}
             for side in SIDES]
    return {"X": features(*sides), "y": np.concatenate(labels), "surface": np.concatenate(surfaces),
            "xy": np.column_stack([x, y]).astype("int64")}


def build_samples(split_rows: list[dict], events_path: Path = EVENTS, cache: Path = CACHE) -> dict:
    events, contours = load_events(events_path)
    validate_split(split_rows, events)
    by_id = {e["properties"]["event_id"]: e for e in events}
    result = {}
    for split in ("train", "validation"):
        parts = [sample_event(by_id[row["event_id"]], contours,
                              (row["before_date"], row["after_date"]), cache)
                 for row in split_rows if row["split"] == split]
        if not parts:
            raise ValueError(f"в split.csv нет событий {split}")
        merged = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
        # Один пиксель местности — один пример (окна соседних событий одной группы перекрываются).
        _, first = np.unique(merged["xy"], axis=0, return_index=True)
        keep = np.sort(first)
        result[split] = {key: value[keep] for key, value in merged.items()}
    overlap = set(map(tuple, result["train"]["xy"])) & set(map(tuple, result["validation"]["xy"]))
    if overlap:
        raise ValueError(f"train и validation делят {len(overlap)} пикселей местности")
    return result


def scores(pred: np.ndarray, truth: np.ndarray) -> dict:
    tp = int(np.sum((pred == 1) & (truth == 1)))
    fp = int(np.sum((pred == 1) & (truth == 0)))
    fn = int(np.sum((pred == 0) & (truth == 1)))
    ratio = lambda num, den: round(num / den, 4) if den else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn), "iou": ratio(tp, tp + fp + fn),
            "dice": ratio(2 * tp, 2 * tp + fp + fn)}


def dnbr_rule(X: np.ndarray, threshold=DEFAULT_THRESHOLD) -> np.ndarray:
    return (X[:, FEATURES.index("dNBR")] >= threshold).astype("uint8")


def train_rf(samples: dict):
    from sklearn.ensemble import RandomForestClassifier
    train, validation = samples["train"], samples["validation"]
    grid = []
    for params in RF_GRID:
        model = RandomForestClassifier(**RF_FIXED, **params).fit(train["X"], train["y"])
        grid.append((params, scores(model.predict(validation["X"]), validation["y"])["iou"], model))
    best = max(grid, key=lambda item: item[1])   # при равенстве — первая (более простая) настройка
    return best[2], best[0], [(p, s) for p, s, _ in grid]


def read_processed(data: Path, side: str) -> dict:
    with rasterio.open(data / side / "RGB.tif") as rgb, \
            rasterio.open(data / side / "B8A.tif") as nir, rasterio.open(data / side / "B12.tif") as swir:
        return {"B04": rgb.read(1), "B8A": nir.read(1), "B12": swir.read(1)}


def predict_rf(model, data: Path, out: Path, rows_per_chunk: int = 128) -> dict:
    """Маска RF на сетке valid.tif, коды 0/1/255; признаки считаются полосами строк."""
    mask_path = data / "valid.tif"
    check_output(out, data / "before", data / "after", mask_path)
    before, after = read_processed(data, "before"), read_processed(data, "after")
    with rasterio.open(mask_path) as src:
        valid = src.read(1) == 1
        profile = dict(driver="GTiff", width=src.width, height=src.height, count=1, dtype="uint8",
                       nodata=NO_ESTIMATE, crs=src.crs, transform=src.transform, compress="deflate",
                       tiled=True, blockxsize=256, blockysize=256)
        pixel_ha = abs(src.transform.a * src.transform.e) / 10_000
    codes = np.full(valid.shape, NO_ESTIMATE, dtype="uint8")
    for start in range(0, valid.shape[0], rows_per_chunk):
        rows = slice(start, start + rows_per_chunk)
        X = features(*({k: v[rows] for k, v in side.items()} for side in (before, after)))
        ok = valid[rows].ravel() & np.isfinite(X).all(axis=1)
        block = np.full(ok.size, NO_ESTIMATE, dtype="uint8")
        if ok.any():
            block[ok] = model.predict(X[ok]).astype("uint8")
        codes[rows] = block.reshape(-1, valid.shape[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(codes, 1)
    burned, missing = int((codes == BURNED).sum()), int((codes == NO_ESTIMATE).sum())
    stats = {"valid_pixels": int(codes.size - missing), "burned_pixels": burned,
             "no_estimate_pixels": missing, "burned_ha": round(burned * pixel_ha, 4)}
    verify_output(out, mask_path, stats)
    return stats


def evaluation_area(data: Path, reference: Path, background: Path | None):
    """Одинаковая область для обоих методов: пригодность × (контур ∪ проверенные фоновые окна)."""
    with rasterio.open(data / "valid.tif") as src:
        valid = src.read(1) == 1
        shape, transform, crs = valid.shape, src.transform, src.crs
    geometry = json.loads(reference.read_text(encoding="utf-8"))
    geometry = geometry["features"][0]["geometry"] if "features" in geometry else geometry.get("geometry", geometry)
    burned = rasterize([transform_geom("EPSG:4326", crs, geometry)], out_shape=shape, transform=transform) == 1
    unburned = np.zeros(shape, dtype=bool)
    if background:
        for roi in json.loads(background.read_text(encoding="utf-8"))["features"]:
            r0, c0, r1, c1 = roi["properties"]["bounds_0based_half_open_rc"]
            unburned[r0:r1, c0:c1] = True
    unburned &= ~burned
    labels = np.full(shape, NO_ESTIMATE, dtype="uint8")
    labels[unburned & valid] = 0
    labels[burned & valid] = 1
    return labels


def evaluate_mask(path: Path, labels: np.ndarray) -> dict:
    with rasterio.open(path) as src:
        codes = src.read(1)
    area = labels != NO_ESTIMATE
    if np.any(codes[area] == NO_ESTIMATE):
        raise ValueError(f"{path}: в области оценки есть пиксели без прогноза")
    result = scores(codes[area], labels[area])
    burned = int((codes == BURNED).sum())
    return {**result, "eval_pixels": int(area.sum()), "eval_burned_px": int((labels == 1).sum()),
            "eval_unburned_px": int((labels == 0).sum()), "burned_px_full_window": burned,
            "burned_ha_full_window": round(burned * 0.04, 2)}


def run(data: Path, reference: Path, background: Path | None, db: Path, track: bool) -> dict:
    split_rows = read_split()
    samples = build_samples(split_rows)
    model, best, grid = train_rf(samples)
    validation = samples["validation"]
    val_rf = scores(model.predict(validation["X"]), validation["y"])
    val_dnbr = scores(dnbr_rule(validation["X"]), validation["y"])
    surface_fp = {SURFACES[code]: {"rf_fp": int(np.sum(model.predict(validation["X"][m]) == 1)) if m.any() else 0,
                                   "dnbr_fp": int(np.sum(dnbr_rule(validation["X"][m]) == 1)),
                                   "pixels": int(m.sum())}
                  for code in SURFACES for m in [(validation["surface"] == code)]}
    out_dnbr, out_rf = data / "mask.tif", data / "mask_rf.tif"
    predict(data / "before", data / "after", data / "valid.tif", out_dnbr, scale=1, offset=0)
    stats_rf = predict_rf(model, data, out_rf)
    labels = evaluation_area(data, reference, background)
    test_dnbr, test_rf = evaluate_mask(out_dnbr, labels), evaluate_mask(out_rf, labels)
    importance = dict(sorted(zip(FEATURES, map(lambda v: round(float(v), 4), model.feature_importances_)),
                             key=lambda item: -item[1]))
    counts = {split: {"events": sum(r["split"] == split for r in split_rows),
                      "positive": int((s["y"] == 1).sum()), "negative": int((s["y"] == 0).sum())}
              for split, s in samples.items()}
    report = {"split_sha256": sha256(SPLIT), "events_sha256": sha256(EVENTS), "samples": counts,
              "rf_params": {**RF_FIXED, **best}, "rf_grid_validation_iou": [
                  {**p, "iou": s} for p, s in grid],
              "validation": {"dnbr_firemon": val_dnbr, "random_forest": val_rf,
                             "false_positives_by_surface": surface_fp},
              "test_arkhara": {"evaluation_area": "valid × (контур Greenpeace 39429 ∪ фоновые окна "
                                                  "B01–B04 из задачи №3)" if background else
                                                  "valid × контур Greenpeace 39429",
                               "dnbr_firemon": test_dnbr, "random_forest": test_rf},
              "feature_importance": importance,
              "masks": {"dnbr_firemon": {"path": "data/processed/mask.tif",
                                         "fingerprint": mask_fingerprint(out_dnbr)},
                        "random_forest": {"path": "data/processed/mask_rf.tif",
                                          "fingerprint": mask_fingerprint(out_rf), **stats_rf}}}
    if track:
        report["mlflow_runs"] = log_runs(db, report, model, out_dnbr, out_rf, data, reference, background)
    COMPARISON.parent.mkdir(parents=True, exist_ok=True)
    COMPARISON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def log_runs(db, report, model, out_dnbr, out_rf, data, reference, background) -> dict:
    mlflow = connect_mlflow(db, EXPERIMENT)
    import mlflow.sklearn
    common = {"split_sha256": report["split_sha256"][:12], "events_sha256": report["events_sha256"][:12],
              "data": str(data), "reference": str(reference), "background": str(background or ""),
              "test_pair": "-".join(TEST_PAIR), "dev_pair": "-".join(DEV_PAIR),
              "split_rule": SPLIT_RULE, "event_check": f"contrast_before<={MAX_CONTRAST_BEFORE}, "
                                                       f"gain>={MIN_CONTRAST_GAIN}, valid>={MIN_VALID_SHARE}"}
    tags = {"git_commit": git_commit(), "command": shlex.join(sys.argv),
            "train_events": ",".join(r["event_id"] for r in read_split() if r["split"] == "train"),
            "validation_events": ",".join(r["event_id"] for r in read_split() if r["split"] == "validation"),
            "test_event": TEST_ID,
            "limitation": "обучение и подбор на паре 17.04–05.05, проверка на Архаре 05.05–22.05: "
                          "разные периоды весны; на Архаре ничего не подбиралось, порог вероятности RF 0,5"}
    flat = lambda prefix, d: {f"{prefix}_{k}": v for k, v in d.items() if isinstance(v, (int, float))}
    runs = {}
    with mlflow.start_run(run_name="dnbr-firemon-0.1") as run:
        mlflow.log_params({**common, "method": "dnbr_threshold", "threshold": DEFAULT_THRESHOLD})
        mlflow.log_metrics({**flat("val", report["validation"]["dnbr_firemon"]),
                            **flat("test", report["test_arkhara"]["dnbr_firemon"])})
        mlflow.set_tags({**tags, "threshold_source": THRESHOLD_SOURCE,
                         "mask_fingerprint": report["masks"]["dnbr_firemon"]["fingerprint"],
                         "replay_command": "python burn_mask.py predict --before data/processed/before "
                                           "--after data/processed/after --mask data/processed/valid.tif "
                                           "--scale 1 --out data/processed/mask.tif"})
        mlflow.log_artifact(str(out_dnbr), "prediction")
        mlflow.log_artifact(str(SPLIT), "dataset")
        runs["dnbr_firemon"] = run.info.run_id
    with mlflow.start_run(run_name="random-forest") as run:
        mlflow.log_params({**common, "method": "random_forest", **report["rf_params"],
                           "features": ",".join(FEATURES), "train_positive": report["samples"]["train"]["positive"],
                           "train_negative": report["samples"]["train"]["negative"],
                           "probability_threshold": 0.5})
        mlflow.log_metrics({**flat("val", report["validation"]["random_forest"]),
                            **flat("test", report["test_arkhara"]["random_forest"]),
                            **{f"grid_iou_depth{g['max_depth']}_leaf{g['min_samples_leaf']}": g["iou"]
                               for g in report["rf_grid_validation_iou"]},
                            **{f"importance_{k}": v for k, v in report["feature_importance"].items()}})
        mlflow.set_tags({**tags, "mask_fingerprint": report["masks"]["random_forest"]["fingerprint"],
                         "replay_command": f"python rf_experiment.py replay --run-id {run.info.run_id}"})
        # Модель обучена в этом же запуске, поэтому тип узлов дерева sklearn помечается доверенным.
        mlflow.sklearn.log_model(model, name="model", skops_trusted_types=["sklearn.tree._tree.Tree"])
        mlflow.log_artifact(str(out_rf), "prediction")
        mlflow.log_artifact(str(SPLIT), "dataset")
        mlflow.log_artifact(str(EVENTS), "dataset")
        runs["random_forest"] = run.info.run_id
    return runs


def replay(db: Path, run_id: str, out: Path) -> tuple[bool, str]:
    mlflow = connect_mlflow(db, EXPERIMENT)
    import mlflow.sklearn
    run = mlflow.get_run(run_id)
    model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    stats = predict_rf(model, Path(run.data.params["data"]), out)
    fingerprint = mask_fingerprint(out)
    same = fingerprint == run.data.tags["mask_fingerprint"]
    return same, (f"RF: гарь {stats['burned_pixels']} пикс. ({stats['burned_ha']} га). Отпечаток маски "
                  f"{'совпал' if same else 'НЕ совпал'}: {fingerprint[:16]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("select-events")
    select.add_argument("--layer", required=True, type=Path, help="burned_area_2020_topology.shp")
    download = commands.add_parser("fetch")
    download.add_argument("--selected", action="store_true", help="Только пара разработки для train и validation")
    commands.add_parser("check-events")
    go = commands.add_parser("run")
    go.add_argument("--data", type=Path, default=Path("data/processed"))
    go.add_argument("--reference", type=Path, default=Path("docs/01-data/reference/selected_fire.geojson"))
    go.add_argument("--background", type=Path, help="Проверенные фоновые окна Архары (GeoJSON задачи №3)")
    go.add_argument("--track", action="store_true")
    again = commands.add_parser("replay")
    again.add_argument("--run-id", required=True)
    again.add_argument("--out", type=Path, default=Path("data/processed/replay_mask_rf.tif"))
    for sub in (go, again):
        sub.add_argument("--mlflow-db", type=Path, default=REPO / "mlflow.db")
    args = parser.parse_args()
    try:
        if args.command == "select-events":
            collection = select_events(args.layer, EVENTS)
            events = [f for f in collection["features"] if f["properties"]["role"] == "event"]
            print(f"Кандидатов: {len(events)} из {collection['selection']['candidates_total']}; "
                  f"соседних контуров: {len(collection['features']) - len(events)} → {EVENTS}")
        elif args.command == "fetch":
            fetch(selected_only=args.selected)
        elif args.command == "check-events":
            table = check_events()
            for split in ("train", "validation", "excluded"):
                print(f"{split}: {sum(r['split'] == split for r in table)}")
            print(f"Разбиение: {SPLIT}; картинки для проверки: {QUICKLOOKS}")
        elif args.command == "run":
            report = run(args.data, args.reference, args.background, args.mlflow_db, args.track)
            print(json.dumps({k: report[k] for k in ("samples", "rf_params", "validation", "test_arkhara",
                                                     "masks", "mlflow_runs") if k in report},
                             ensure_ascii=False, indent=2))
        else:
            same, message = replay(args.mlflow_db, args.run_id, args.out)
            print(message)
            if not same:
                parser.exit(1)
    except (ValueError, rasterio.errors.RasterioError, OSError, KeyError) as exc:
        parser.exit(1, f"Ошибка: {exc}\n")


if __name__ == "__main__":
    main()
