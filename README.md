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

`Dataset` принимает именованные DataFrame и имя колонки времени для каждого из них. В `forecasts` ключ задаёт отсечку, а список — точные даты прогнозов. `run()` возвращает `Report` с таблицами `predictions` и `metrics`. Из `forecast_benchmark` также можно импортировать `ForecastAdapter` и `ForecastRequest` для своего адаптера, а `evaluate()` — для пересчёта метрик по готовым прогнозам.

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

Chronos-2 выдаёт медианный прогноз для каждой цели независимо. Aurora получает цены в исходных единицах и возвращает медиану сгенерированных траекторий. Обе конфигурации Aurora используют один загруженный экземпляр модели.

В список `models` также можно добавить `LinearTrendAdapter(time_columns=time_columns, calendar=calendar)` из `forecast_benchmark.adapters`. Он строит отдельную прямую по истории каждой цели методом наименьших квадратов и продолжает её по торговым шагам. Если в окне одна точка, адаптер повторяет её значение.
