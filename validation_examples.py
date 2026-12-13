"""Автономные фрагменты двух ложных срабатываний RF относительно разметки валидации."""

import json
from pathlib import Path

import numpy as np

import rf_experiment as rf


def select_point(sample, prediction, layers):
    """Среди срабатываний только RF на зеленеющем фоне взять первое с пригодной окрестностью."""
    candidates = np.flatnonzero((sample["y"] == 0) & (sample["surface"] == 3)
                                & (prediction == 1) & (rf.dnbr_rule(sample["X"]) == 0))
    for i in candidates:
        x, y = sample["xy"][i]
        col, row = (~layers["transform"]) @ (x, y)
        row, col = int(row), int(col)
        if min(row, col) < 15:
            continue
        region = np.s_[row-15:row+16, col-15:col+16]
        valid = layers["valid"][region]
        if valid.shape == (31, 31) and valid.all() and layers["far"][row, col]:
            return i, region
    raise ValueError("Нет подходящей точки с полностью наблюдаемой окрестностью")


def panel(data, side, region):
    channels = [data[f"{side}_{band}"][region] for band in ("B12", "B8A", "B04")]
    rgb = np.stack(channels, axis=-1)
    colors = np.round(255 * np.clip(rgb / 0.4, 0, 1) ** 0.8).astype("uint8")
    return "".join(f'<i style="background:#{r:02x}{g:02x}{b:02x}"></i>'
                   for r, g, b in colors.reshape(-1, 3))


def prediction_panel(model, layers, region):
    data = layers["data"]
    sides = [{band: data[f"{side}_{band}"][region] for band in ("B04", "B8A", "B12")}
             for side in rf.SIDES]
    pred = model.predict(rf.features(*sides)).reshape(31, 31)
    reference = layers["any_burn"][region]
    if pred[15, 15] != 1 or reference[15, 15]:
        raise ValueError("Центр фрагмента не соответствует ложному срабатыванию RF")
    # Код 3 означает совпадение прогноза и сезонного контура.
    palette = ("#e4ebe8", "#db571e", "#147f91", "#543773")
    return "".join(f'<i style="background:{palette[code]}"></i>'
                   for code in (pred + 2 * reference).ravel())


def render(model, expected):
    events, contours = rf.load_events()
    rows = rf.read_split()
    rf.validate_split(rows, events)
    by_id = {e["properties"]["event_id"]: e for e in events}
    cards, truth, predicted = [], [], []
    for row in rows:
        if row["split"] != "validation":
            continue
        key = row["event_id"]
        event = by_id[key]
        sample = rf.sample_event(event, contours, rf.DEV_PAIR)
        layers = rf.event_layers(event, contours, rf.DEV_PAIR)
        pred = model.predict(sample["X"])
        truth.append(sample["y"])
        predicted.append(pred)
        i, region = select_point(sample, pred, layers)
        x, y = sample["xy"][i]
        values = dict(zip(rf.FEATURES, sample["X"][i]))
        before, after = (panel(layers["data"], side, region) for side in rf.SIDES)
        fp = int(np.sum((sample["y"] == 0) & (pred == 1)))
        n = int(np.sum(sample["y"] == 0))
        cards.append(f"""<section><h2>{key}</h2>
        <p>Ложные срабатывания RF на фоне участка — {fp} из {n}</p>
        <div class="pair"><div>17 апреля 2020<div class="grid">{before}</div></div>
        <div>5 мая 2020<div class="grid">{after}</div></div>
        <div>RF и контуры<div class="grid">{prediction_panel(model, layers, region)}</div></div></div>
        <b>Разметка — фон · RF — гарь · dNBR — фон</b>
        <p>dNBR {values['dNBR']:.4f} · NDVI после {values['NDVI_after']:.4f}</p>
        <small>EPSG:32652 · E {x} м · N {y} м</small></section>""")
    metrics = rf.scores(np.concatenate(predicted), np.concatenate(truth))
    if metrics != expected:
        raise ValueError("Результаты модели расходятся с отчётом валидации")
    return f"""<!doctype html><html lang="ru"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Проверка ложных срабатываний Random Forest</title>
    <style>
    body{{font:16px/1.5 "Segoe UI",sans-serif;background:#f3f5f2;color:#173f36;
    max-width:1200px;margin:2% auto;padding:0 2%}} h1,h2,p{{margin:0 0 10px}}
    main,.pair{{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:14px 0}}
    .pair{{grid-template-columns:repeat(3,1fr);gap:10px;font-size:14px}}
    section{{padding:18px;border:1px solid #dce3dd;border-radius:12px;background:white}}
    .grid{{display:grid;grid-template-columns:repeat(31,1fr);aspect-ratio:1;margin-top:6px}}
    i:nth-child(481){{outline:2px solid #ffdc13;box-shadow:0 0 0 4px #222;z-index:1}}
    small{{color:#48635e}} @media(max-width:850px){{main{{grid-template-columns:1fr}}}}
    @media(max-width:520px){{.pair{{grid-template-columns:1fr}}}}
    </style><h1>Где Random Forest принимает фон за гарь</h1>
    <p>Два участка валидации · 17 апреля — 5 мая 2020 года · тайл 52UEV</p>
    <p>Жёлтая рамка отмечает один пиксель 20 × 20 м. Каждый фрагмент охватывает 620 × 620 м.
    Условные цвета соответствуют каналам B12, B8A и B04. Шкала одинакова на обе даты.</p>
    <p>Справа показано сравнение с сезонными контурами. Оранжевый — только прогноз RF,
    бирюзовый — только контур, фиолетовый — совпадение, серый — фон по обоим слоям.</p>
    <main>{''.join(cards)}</main>
    <p>На 6 000 фоновых пикселях валидации RF отметил гарь {metrics['fp']} раз.
    Для иллюстрации взято по одному случаю из верхней трети фона по NDVI,
    где dNBR ниже порога 0,10. Это отдельные события за апрель и начало мая.
    Контрольный участок Архары в эту выборку не входит.</p>
    <p>Фоновая метка задана по расстоянию от сезонных контуров на растровой сетке.
    Ошибка установлена относительно этой разметки. Полевой проверки нет.</p>
    <small>Contains modified Copernicus Sentinel data 2020 · Контуры © Участники проекта
    по картографированию пожаров Greenpeace 2020, CC BY-SA 2.0</small></html>"""


if __name__ == "__main__":
    import mlflow.sklearn
    report = json.loads(rf.COMPARISON.read_text(encoding="utf-8"))
    if report["split_sha256"] != rf.sha256(rf.SPLIT) or report["events_sha256"] != rf.sha256(rf.EVENTS):
        raise ValueError("Разбиение или контуры отличаются от использованных в эксперименте")
    rf.connect_mlflow(rf.REPO / "mlflow.db", rf.EXPERIMENT)
    model = mlflow.sklearn.load_model(f"runs:/{report['mlflow_runs']['random_forest']}/model")
    html = render(model, report["validation"]["random_forest"])
    output = Path("data/processed/validation-examples.html")
    output.write_text(html, encoding="utf-8")
    print(output)
