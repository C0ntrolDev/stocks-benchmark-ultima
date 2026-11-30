# Forecast Benchmark

Ядро бэктеста находится в `forecast_benchmark/core`. Реализации моделей находятся в `forecast_benchmark/adapters`.

## Установка

Нужен Python 3.11 или новее. Из корня репозитория установи пакет в своё Python-окружение:

```sh
python -m pip install .
```

Для разработки можно поставить пакет командой `python -m pip install -e .` или `uv pip install -e .`. Базовые адаптеры доступны сразу. Для Chronos-2 и Aurora установи дополнительные зависимости командой `python -m pip install '.[chronos,aurora]'`.

## Быстрый запуск

После установки этот код можно запустить из любого каталога или в ноутбуке.

```python
from datetime import timedelta

import pandas as pd

from forecast_benchmark import Dataset, run
from forecast_benchmark.adapters import LastValueAdapter

dates = pd.date_range("2025-02-03", periods=4)
market = pd.DataFrame({"close_at": dates, "close": [100, 102, 101, 105]})

report = run(
    dataset=Dataset({"market": market}, {"market": "close_at"}),
    models=[LastValueAdapter()],
    targets=["market.close"],
    forecasts={dates[1]: [dates[2], dates[3]]},
    history_window=timedelta(days=30),
)

print(report.predictions[["target_at", "prediction", "actual"]])
print(report.metrics[["metric", "value"]])
```

На отсечке 4 февраля адаптер видит цены `100` и `102`, поэтому прогнозирует `102` на обе даты. Факты равны `101` и `105`, MAE равна `2.0`.

## Публичный API

Основные функции и типы импортируются из `forecast_benchmark`.

| Вызов | Когда и как использовать |
|---|---|
| `Dataset(tables, time_columns)` | Передай готовые DataFrame по именам, например `{"market": quotes}`, и укажи колонку времени каждой таблицы, например `{"market": "close_at"}`. |
| `dataset.slice(cutoff, history_window, history_windows=None)` | Посмотри, какие строки увидит модель. Окно закрыто справа, `(cutoff - window, cutoff]`. Длительность можно переопределить по имени таблицы. |
| `run(dataset, models, targets, forecasts, history_window, ...)` | Сравни адаптеры с уникальными именами на одном расписании. Укажи цели как `["market.close"]`, а расписание как `{cutoff: [date1, date2]}`. На каждую дату после отсечки нужен один факт для каждой цели. Для скользящего прогона передай несколько отсечек. |
| `evaluate(report.predictions, metrics=None)` | Пересчитай метрики по готовым прогнозам. В `run()` и `evaluate()` по умолчанию используется MAE. Передай `metrics={"mse": mse}`, чтобы выбрать MSE. |

`report.predictions` хранит модель, отсечку, дату прогноза, цель, прогноз и факт. `report.metrics` хранит значение метрики и число прогнозов `n_scored` для каждой пары «модель, цель». Функция метрики получает одномерные массивы `(y_true, y_pred)` в порядке отсечки и даты прогноза.

Для своего адаптера задай `name` и реализуй `predict(history, request)` по контракту `ForecastAdapter`. `history` содержит срезы таблиц, а `ForecastRequest` — отсечку, даты и цели. Верни DataFrame с одной строкой на запрошенную дату, колонкой `target_at` и колонками с полными именами целей.

## Адаптеры

Адаптеры импортируются из `forecast_benchmark.adapters`.

| Адаптер | Как подключить |
|---|---|
| `LastValueAdapter` | Добавь `LastValueAdapter()` в `models`. Он повторяет последнее непропущенное значение каждой цели. |
| `LinearTrendAdapter` | Передай `time_columns` и `calendar`. Адаптер строит прямую по истории каждой цели и продолжает её по торговым шагам. При одной точке повторяет её значение. |
| `Chronos2Adapter` | Вызови `Chronos2Adapter.from_pretrained(time_columns=..., calendar=..., device="cpu")` один раз перед прогоном. Адаптер прогнозирует медиану каждой цели отдельно. |
| `AuroraAdapter` | Передай загруженную модель, её `device`, `time_columns` и `calendar`. Добавь `headlines=("news", "headline")` для варианта с текстом. Итоговый прогноз — медиана сгенерированных траекторий по каждой запрошенной дате. |

## Сравнение четырёх конфигураций

`market` и `news` — загруженные DataFrame. `calendar` — упорядоченные даты торговых закрытий без цен. Календарь должен покрывать историю и все запрошенные даты. `forecasts` задаёт отсечки и даты для оценки.

```python
from datetime import timedelta

from aurora import load_model

from forecast_benchmark import Dataset, run
from forecast_benchmark.adapters import AuroraAdapter, Chronos2Adapter, LastValueAdapter

time_columns = {"market": "close_at", "news": "published_at"}
dataset = Dataset({"market": market, "news": news}, time_columns)

device = "cuda"  # Укажи "cpu" для запуска на CPU.
settings = {"time_columns": time_columns, "calendar": tuple(calendar), "device": device}
aurora = load_model(device=device)

report = run(
    dataset=dataset,
    models=[
        LastValueAdapter(),
        Chronos2Adapter.from_pretrained(**settings),
        AuroraAdapter(aurora, name="aurora_numeric", **settings),
        AuroraAdapter(aurora, name="aurora_headlines", headlines=("news", "headline"), **settings),
    ],
    targets=["market.close"],
    forecasts=forecasts,
    history_window=timedelta(days=30),
    history_windows={"news": timedelta(days=7)},
)
```

Обе конфигурации Aurora используют один загруженный экземпляр модели.
