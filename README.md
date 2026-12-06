# forecast-benchmark

Библиотека сравнивает модели прогнозирования на исторических сценариях. Один прогон строит прогнозы на общей временной оси `anchor`. Модели могут возвращать цены, квантили, сигналы и другие типизированные выходы. Факты для оценки строятся отдельно из того же снимка данных.

## Установка

Требуется Python 3.11 или новее. Из корня репозитория выполните `python -m pip install -e .`. Для ядра и базовых адаптеров достаточно NumPy и pandas. Модельные SDK подключаются через extras `chronos`, `aurora`, `timestral` и `timesfm`. Например, `python -m pip install -e '.[chronos,timesfm]'`. См. [настройки адаптеров](MODELS.md).

## Быстрый старт

```python
from datetime import timedelta

import pandas as pd

from forecast_benchmark import Dataset, MAE, MSE, Scenario, rolling, run
from forecast_benchmark.adapters import LastValueAdapter, LinearTrendAdapter

dates = pd.to_datetime(["2025-02-05", "2025-02-06", "2025-02-07", "2025-02-10", "2025-02-11"])
market = pd.DataFrame({"close_at": dates, "close": [100.0, 102.0, 101.0, 105.0, 107.0]})
dataset = Dataset({"market": market}, {"market": "close_at"})
scenarios = [
    Scenario(
        name="two_steps",
        steps=rolling(cutoffs=dates[1:3], steps_ahead=2, target_dates="last"),
        history_windows={"market.close": timedelta(days=30)},
    )
]
models = [LastValueAdapter(), LinearTrendAdapter()]
report = run(dataset, models, "market.close", scenarios, metrics={"mae": MAE(), "mse": MSE()})
print(report.predictions)
print(report.actuals)
print(report.metrics)
```

Сценарий прогнозирует второе следующее наблюдение после каждой отсечки. Для отсечки 7 февраля запрос содержит только 11 февраля, а траектория включает 10 и 11 февраля. Обе даты взяты из таблицы `market`. Адаптеры получают историю только до отсечки включительно. `target_dates="all"` включает в оценку обе даты каждого шага. Точные даты можно задать через `ForecastStep(cutoff, forecast_dates)`, а серию отсечек по периоду — через `rolling(start_date=..., end_date=..., steps_ahead=...)`.

## Прогноз направления и повторная оценка

На основе готового базового адаптера можно построить новую конфигурацию. `derive` получает текущие прогнозы, ограниченную историю и запрос. Правило для фактов получает последнюю наблюдавшуюся цену закрытия к отсечке из `TruthContext.cutoff_row`.

```python
from forecast_benchmark import Accuracy, Actuals, evaluate

trend = models[1].derive(
    "is_up",
    bool,
    lambda points, history, request: points.prediction > history.series(request.anchor).iloc[-1],
)
facts = Actuals().column("market.close", name="actual").derive(
    "is_up",
    bool,
    lambda points, truth: points.actual > truth.cutoff_row["close"],
)
metrics = {"mae": MAE(), "direction": Accuracy("is_up", "is_up")}
mixed = run(
    dataset, [models[0], trend], "market.close", scenarios,
    actuals=facts, metrics=metrics, strict_metrics=False,
)

scores = evaluate(
    mixed.predictions,
    dataset=dataset,
    anchor="market.close",
    scenarios=scenarios,
    schemas=mixed.schemas,
    actuals=facts.select("is_up"),
    metrics={"direction": Accuracy("is_up", "is_up")},
    strict_metrics=False,
)
print(scores)
```

`mixed.predictions` содержит идентификаторы модели и шага, `prediction` для обеих моделей и `is_up` для линейного тренда. `mixed.actuals` содержит одну строку фактов на дату каждого шага. `mixed.metrics` содержит оценки по модели и сценарию. При `strict_metrics=False` оценка направления доступна для модели с колонкой `is_up`, а MAE считается для обеих. `evaluate()` использует сохранённые прогнозы и позволяет построить новые факты и выбрать другие метрики.

Для распределений используйте `PinballLoss({0.1: "q0.1", 0.9: "q0.9"})`, а для вероятности бинарного события — `BrierScore(pred="prob_up", actual="is_up")`. Пользовательская метрика принимает `Evaluation` и возвращает одно конечное вещественное число. Полный контракт описан в [SPEC.md](SPEC.md).

## Проверка

```sh
.venv/bin/python -m unittest discover -s tests -v
git diff --check
```

Ядро и тесты работают офлайн. Интеграции с SDK в тестах проверяются заглушками.
