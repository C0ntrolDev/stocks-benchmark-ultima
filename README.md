# Forecast Benchmark

Ядро бэктеста находится в `forecast_benchmark/core`. Реализации моделей находятся в `forecast_benchmark/adapters`.

Базовые адаптеры используют зависимости ядра. Для сравнения с Chronos-2 и Aurora установи дополнительные SDK командой `pip install '.[chronos,aurora]'`.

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
