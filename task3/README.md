# Issue №3: проверка качества карты гари

**Выбранное командой событие:** `AMUR-2020-SHP39429`, Архаринский участок, Sentinel-2B L2A, 5 и 22 мая 2020 г. (ID сцен и сетка в [паспорте PR №5](https://github.com/GundosCore/amur-burned-area/pull/5)). Это не Camp Fire и не MTBS. Контур — запись 39429 сезонного слоя весенних пожаров, а не датированная пиксельная эталонная карта.

## Повтор входов и прогноза

Нужны файлы из командных веток PR №5 (`data/vladimir-scene-prep`, коммит `f0877fe427aaa4ca25377ac85e24ff3e4cbfd0ef`) и №8 (`nikita/dnbr-mask`, коммит `4817065b8e721b78ec25b8593f44a3b9a6e0b21d`). Пока они не в общей ветке, возьмите соответствующие файлы из этих коммитов в одном рабочем каталоге, не переписывая соседние ветки. Зависимости Python 3.12: numpy 2.5.5, rasterio 1.5.2, fiona 1.10.1; matplotlib 3.10.8 нужен для PNG. Это отдельный проверочный запуск без нового подбора и без обучения.

```bash
python prepare_data.py --pair docs/01-data/pair.json --extent
python validate_inputs.py --before data/processed/before --after data/processed/after --mask data/processed/valid.tif
python burn_mask.py predict --before data/processed/before --after data/processed/after --mask data/processed/valid.tif --threshold 0.1 --scale 1 --offset 0 --out data/processed/prediction.tif
```

Командный код повторно загружает окна всех 12 COG и сверяет хеши массива, геопривязку и маску: 313 416 из 314 368 пригодны. Предсказано 17 021 пикселей (680,84 га по UTM-сетке). Два запуска прогноза дали побайтно одинаковые GeoTIFF в проверенной среде; fingerprint `d5ca594046b06069`. Это площадь прогноза для полного окна, не площадь метрики и не площадь сезонного контура. Подготовленные спектральные каналы уже в единицах отражения, поэтому `--scale 1`.

## Опорный контур, границы оценки и утечка

Владимир зафиксировал светлую пойму 5 мая, шлейф, похожий на дым, 7 мая, и частичное потемнение к 10 мая при облаках. Эта хронология согласуется с событием, но не устанавливает даты выгорания каждой части полигона; сезонный продукт заканчивается 15 мая, а кадр после датирован 22 мая. Снимки и опорный источник см. в PR №5. Сравнение ниже условно относительно выбранного контура. Пограничное правило — центр пикселя (GDAL `all_touched=False`). Совпадающая UTM-сетка EPSG:32652, 20×20 м, 0,04 га на ячейку (планарная площадь). Исключены NoData и пиксели вне совместной маски пригодности; маска оставляет SCL 4/5 плюс конечное значение всех нужных каналов на обе даты. Отсутствие полигона не означает фон.

Порог dNBR ≥ 0,10 получен как внешний [порог FIREMON, по версии PR №8](https://github.com/GundosCore/amur-burned-area/pull/8), не оптимизировался на Архаре, обучение и подбор на размеченных событиях не проводились; Random Forest не обучен. Это проверка зафиксированного baseline на одной паре, не итог сравнения моделей. Историю модели и отсутствующие списки не заменять предположениями: `[]` в фиксированном baseline означает, что обучение и подбор не выполнялись, а не то, что нам не дали списки.

```bash
python task3/audit_reference.py --prediction data/processed/prediction.tif --valid data/processed/valid.tif --reference docs/01-data/reference/selected_fire.geojson --passport docs/01-data/pair.json --extent-mask data/processed/extent/inside.tif --out reports/task3/reference-overlap.json
python -m unittest discover -s task3 -p 'test_*.py' -v
```

В [отчёте перекрытия](reference-overlap.json) зафиксированы измеренные значения. В полной маске 15 226 прогнозных ячеек внутри контура, 52 665 внутри него не помечены прогнозом, 1 795 с положительным прогнозом вне контура остаются неизвестными. Покрытие пригодной части контура — 22,43%; это условный recall относительно контура, не полнота по независимой разметке. Precision и IoU всего кадра из этих чисел не считаются.

## Оценить на явно размеченной области

`evaluator.py` принимает паспорт оценки, содержащий путь к прогнозу, маске пригодности, опорному выгоревшему контуру и отдельно интерпретированному фону (оба в WGS84 GeoJSON). Область оценки = пригодность × (контур или интерпретированный фон). Не добавляйте остаток окна автоматически. Если разметка фона небольшая и подобрана для разбора, не переносите метрики на весь кадр.

```bash
python task3/evaluator.py task3/config.json --out reports/task3/run1
python task3/evaluator.py task3/config.json --out reports/task3/run2
cmp reports/task3/run1/metrics.json reports/task3/run2/metrics.json
cmp reports/task3/run1/disagreement.tif reports/task3/run2/disagreement.tif
python task3/rank_candidates.py reports/task3/run1/disagreement.tif --out reports/task3/candidates.json
```

Ожидаемо: `cmp` не печатает строк; совпадают и числа, и raster. Ручная проверка четырёх ячеек: прогноз/опора 1/1, 0/1, 1/0, 1/0; последняя исключена. TP=1, FP=1, FN=1, precision=1/2, recall=1/2, IoU=1/3. Нулевой знаменатель -> `null`. Вне области метрики маска имеет NoData=255, код 1 — сравнительный FP, код 2 — сравнительный FN. Для наблюдения пары используйте `python task3/render_evidence.py --help`; GeoTIFF прогноза остаётся на общей сетке для офлайн-карты команды.

**Источники:** «Участники проекта по картографированию пожаров © Greenpeace 2020», [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/); [PANGAEA 939429](https://doi.pangaea.de/10.1594/PANGAEA.939429). Contains modified Copernicus Sentinel data 2020; [условия Copernicus](https://dataspace.copernicus.eu/terms-and-conditions).
