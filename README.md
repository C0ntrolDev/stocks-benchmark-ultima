# forecast-benchmark

Библиотека для сравнения моделей прогнозирования на исторических данных. Эксперимент задаётся сценариями: в какие моменты делать прогноз, какие будущие наблюдения прогнозировать и какую историю разрешено использовать.

`run()` выполняет сценарии для всех моделей и возвращает прогнозы с фактическими значениями и рассчитанные метрики. Один прогон работает с одной целью, например `market.close`. Для другой цели выполняется отдельный прогон.

## Установка

Требуется Python 3.11 или новее. Из корня репозитория:

```sh
python -m pip install -e .
```

Для ядра и базовых моделей достаточно NumPy и pandas. Зависимости модельных SDK устанавливаются отдельно:

```sh
python -m pip install -e '.[chronos]'
python -m pip install -e '.[timestral]'
python -m pip install -e '.[timesfm]'
python -m pip install -e '.[aurora]'
```

Несколько наборов можно установить вместе, например `'.[chronos,aurora]'`. Для CUDA требуется подходящая сборка [PyTorch](https://pytorch.org/get-started/locally/) в том же окружении.

## Быстрый старт

Пример полностью готов к запуску после базовой установки. Он сравнивает последнее известное значение с линейным трендом. На каждой отсечке модели прогнозируют следующие два наблюдения.

```python
from datetime import timedelta

import pandas as pd

from forecast_benchmark import Dataset, Scenario, mae, mse, rolling, run
from forecast_benchmark.adapters import LastValueAdapter, LinearTrendAdapter

at = pd.to_datetime([
    "2025-02-03", "2025-02-04", "2025-02-05", "2025-02-06",
    "2025-02-07", "2025-02-10", "2025-02-11",
])
market = pd.DataFrame({
    "close_at": at,
    "close": [100.0, 102.0, 101.0, 104.0, 103.0, 106.0, 108.0],
    "volume": [1000, 1200, 1100, 1500, 1300, 1600, 1700],
})
dataset = Dataset(
    tables={"market": market},
    time_columns={"market": "close_at"},
)
scenarios = [
    Scenario(
        name="daily_two_steps",
        history_windows={"market.close": timedelta(days=30)},
        steps=rolling(start_date=at[1], end_date=at[4], horizon=2),
    ),
]
models = [LastValueAdapter(), LinearTrendAdapter()]

report = run(
    dataset=dataset,
    models=models,
    target="market.close",
    scenarios=scenarios,
    metrics={"mae": mae, "mse": mse},
)
print(report.predictions)
print(report.metrics)
```

В этом сценарии четыре отсечки: 4, 5, 6 и 7 февраля. На каждой запрашиваются два наблюдения, поэтому на одну модель приходится восемь прогнозов. При переходе к следующей отсечке модель получает уже известные к этому моменту реальные данные. Предыдущие прогнозы в историю не подставляются.

Следующие примеры используют `at`, `market`, `dataset`, `scenarios` и `report` из быстрого старта, если не указано иное.

## Подготовка данных

`Dataset` принимает словарь именованных `pandas.DataFrame` и название колонки времени для каждой таблицы. Полная ссылка `market.close` означает колонку `close` таблицы `market`.

Файлы загружаются и подготавливаются кодом эксперимента. Для таблицы цели необходимы:

- уникальные timestamps; при наличии нескольких инструментов сначала выбирается один инструмент или создаются отдельные таблицы;
- конечные числовые факты на всех запрашиваемых датах прогноза;
- совместимые часовые пояса в данных и сценариях: timestamps с часовым поясом нельзя смешивать с timestamps без него.

`Dataset` сортирует строки по времени. Даты в сценарии — точные моменты времени. Например, строка `"2025-02-07"` означает полночь, поэтому для данных о закрытии торгов следует использовать соответствующий timestamp закрытия. Библиотека не подбирает его автоматически.

Таблицы могут иметь разные временные индексы. Например, новости используют время публикации, а котировки — время наблюдения цены.

## Сценарии и история

`Scenario` объединяет запуски прогноза под одним именем. У него три основных параметра:

| Параметр | Назначение |
| --- | --- |
| `name` | Уникальное имя сценария в прогоне |
| `history_windows` | Разрешённые поля и длительность истории каждого поля |
| `steps` | Список `ForecastStep` или расписание `rolling()` |

Для поля с окном `duration` на отсечке `cutoff` доступны строки из интервала `(cutoff - duration, cutoff]`. Окно задаётся длительностью времени, например `timedelta(days=30)`. Неуказанные поля адаптеру недоступны. Каждое поле сохраняет собственную историю и индекс.

### Запуск после каждого наблюдения в периоде

```python
period_scenario = Scenario(
    name="period",
    history_windows={"market.close": timedelta(days=30)},
    steps=rolling(start_date=at[1], end_date=at[4], horizon=2),
)
```

Обе границы запуска включены. Отсечки выбираются из существующих строк таблицы цели в указанном периоде. `horizon=2` означает следующие две строки строго после каждой отсечки. Для пятницы 7 февраля в примере это понедельник 10 февраля и вторник 11 февраля.

Период ограничивает моменты запуска. Даты прогноза могут выходить за `end_date`. Если для полного горизонта не хватает строк или в периоде нет наблюдений, прогон завершается с ошибкой до первого вызова модели.

### Запуск на выбранных отсечках

```python
selected_scenario = Scenario(
    name="selected_cutoffs",
    history_windows={"market.close": timedelta(days=30)},
    steps=rolling(cutoffs=[at[1], at[3]], horizon=2),
)
```

Отсечки используются в переданном порядке и могут находиться между наблюдениями. Для каждой выбираются следующие `horizon` строк цели. Параметр `cutoffs` и границы периода задаются раздельно.

### Явные даты прогноза

```python
from forecast_benchmark import ForecastStep

explicit_scenario = Scenario(
    name="explicit_dates",
    history_windows={"market.close": timedelta(days=30)},
    steps=[
        ForecastStep(cutoff=at[1], forecast_dates=[at[2], at[4]]),
        ForecastStep(cutoff=at[3], forecast_dates=[at[4]]),
    ],
)
```

Отсечки внутри сценария уникальны. В каждом шаге указываются уникальные даты строго после отсечки. Одна дата может прогнозироваться из нескольких отсечек — такие прогнозы учитываются отдельно.

Для сравнения разных окон истории создаются сценарии с разными именами и одинаковыми шагами. Несколько сценариев передаются одним списком в `run(scenarios=[...])`.

Пропущенные строки и календарные даты не восстанавливаются. Шаговые модели продолжают ряд по существующим наблюдениям таблицы цели.

## Результаты и метрики

`run()` возвращает `Report` с двумя таблицами.

`report.predictions` содержит отдельные прогнозы:

| Колонка | Значение |
| --- | --- |
| `model` | Имя конфигурации модели |
| `scenario` | Имя сценария |
| `cutoff` | Отсечка запуска |
| `target_at` | Дата прогнозируемого наблюдения |
| `target` | Полное имя цели |
| `prediction` | Прогноз |
| `actual` | Фактическое значение |

`report.metrics` содержит колонки `model`, `scenario`, `target`, `metric`, `value`, `n_scored`. Метрика считается по всем прогнозам одной модели на одном сценарии. `n_scored` — число переданных ей прогнозов. При перекрывающихся горизонтах прогнозы одной даты из разных отсечек остаются отдельными строками.

По умолчанию считается MAE. Набор метрик задаётся словарём `metrics={"mae": mae, "mse": mse}`. MAE выражена в единицах цели, MSE — в квадрате этих единиц.

Для компактного сравнения:

```python
comparison = report.metrics.pivot(
    index=["model", "scenario"],
    columns="metric",
    values="value",
)
print(comparison)
```

### Повторная оценка

`evaluate()` пересчитывает метрики по готовым прогнозам. Для восстановления контекста требуются те же определения сценариев и тот же снимок данных:

```python
from forecast_benchmark import evaluate

scores = evaluate(
    report.predictions,
    dataset=dataset,
    scenarios=scenarios,
    metrics={"mae": mae, "mse": mse},
)
```

Функция возвращает таблицу того же формата, что `report.metrics`, без вызова моделей. Она проверяет соответствие дат шагам сценария, полноту прогнозов и совпадение фактов с Dataset.

### Пользовательская метрика

Метрика принимает `Evaluation` и возвращает одно конечное число. Она вызывается один раз для каждой группы модели, сценария и цели.

| Доступ | Содержимое |
| --- | --- |
| `evaluation.model`, `evaluation.target` | Имя модели и цель |
| `evaluation.scenario` | Исходный `Scenario` |
| `evaluation.predictions` | Таблица `cutoff`, `target_at`, `actual`, `prediction`, отсортированная по отсечке и дате |
| `evaluation.steps()` | Повторяемый последовательный обход запусков |

Каждый шаг содержит `request`, `history` и таблицу `predictions` с колонками `target_at`, `actual`, `prediction`. История восстанавливается по мере обхода. Таблицы прогнозов и ряды истории выдаются как копии.

Пример оценивает совпадение направления относительно последнего известного значения на каждой отсечке. Отсутствие изменения считается отдельным направлением:

```python
import numpy as np

from forecast_benchmark import Evaluation


def direction_accuracy(evaluation: Evaluation) -> float:
    correct = 0
    total = 0
    for step in evaluation.steps():
        history = step.history.series(evaluation.target)
        if history.empty:
            raise ValueError("direction_accuracy requires target history")
        previous = float(history.iloc[-1])
        points = step.predictions
        predicted = np.sign(points.prediction.to_numpy(dtype=float) - previous)
        actual = np.sign(points.actual.to_numpy(dtype=float) - previous)
        correct += int(np.count_nonzero(predicted == actual))
        total += len(points)
    return correct / total


scores = evaluate(
    report.predictions,
    dataset=dataset,
    scenarios=scenarios,
    metrics={"mae": mae, "direction_accuracy": direction_accuracy},
)
print(scores)
```

## Выбор моделей

Имена моделей в одном прогоне должны быть непустыми и уникальными. Для сравнения нескольких конфигураций одного адаптера имя задаётся через `name`.

Базовые адаптеры доступны после основной установки:

| Адаптер | Прогноз |
| --- | --- |
| `LastValueAdapter()` | Последнее непустое значение цели |
| `LinearTrendAdapter()` | Линейный тренд по последовательности наблюдений |
| `MeanAdapter(window_size=None)` | Среднее разрешённой истории |
| `MedianAdapter(window_size=None)` | Медиана разрешённой истории |

У `MeanAdapter` и `MedianAdapter` параметр `window_size` ограничивает число последних наблюдений внутри уже разрешённой истории. Например, `MeanAdapter(window_size=5, name="mean_5")` использует не более пяти строк.

Модельные адаптеры загружаются через `from_pretrained()`:

| Адаптер | Зависимости | Модель по умолчанию |
| --- | --- | --- |
| `Chronos2Adapter` | `.[chronos]` | `amazon/chronos-2` |
| `TimestralAdapter` | `.[timestral]` | `mistralai/Timestral-209M` |
| `TimesFM3Adapter` | `.[timesfm]` | `google/timesfm-3.0-pytorch` |
| `AuroraAdapter` | `.[aurora]` | Загрузчик пакета Aurora |

Например, Chronos можно сравнить с базовой моделью на сценарии из быстрого старта:

```python
from forecast_benchmark.adapters import Chronos2Adapter

chronos = Chronos2Adapter.from_pretrained(device="cpu")
chronos_report = run(
    dataset=dataset,
    models=[LastValueAdapter(), chronos],
    target="market.close",
    scenarios=scenarios,
    metrics={"mae": mae, "mse": mse},
)
```

Загрузка выполняется один раз при создании адаптера. Готовый адаптер используется для всех шагов и сценариев прогона.

### Устройство и веса

`device="cpu"`, `"cuda"` и `"cuda:N"` задают устройство явно. `device="auto"` выбирает CUDA при её доступности в PyTorch, иначе CPU. Значение `"cuda"` означает текущее устройство CUDA. Ошибка явно выбранного CUDA не приводит к автоматическому переключению на CPU.

Timestral и TimesFM-3 также поддерживают `model_id`, `revision`, `cache_dir` и `local_files_only`. Для воспроизводимости в `revision` указывается SHA ревизии весов. Например:

```python
from forecast_benchmark.adapters import TimestralAdapter

timestral = TimestralAdapter.from_pretrained(
    device="cpu",
    cache_dir="./model-cache",
)
```

Для TimesFM-3 используется SDK `timesfm[torch]==3.0.2`. Его веса распространяются по [лицензии для некоммерческого, непроизводственного использования](https://huggingface.co/google/timesfm-3.0-pytorch/blob/main/LICENSE).

### Дополнительные исторические признаки

Chronos, Timestral и TimesFM-3 поддерживают `past_covariates`. Поля должны быть разрешены в сценарии, а их timestamps должны совпадать с историей цели. Одного наличия колонки в Dataset недостаточно.

```python
feature_scenarios = [
    Scenario(
        name="price_and_volume",
        history_windows={
            "market.close": timedelta(days=30),
            "market.volume": timedelta(days=30),
        },
        steps=rolling(start_date=at[1], end_date=at[4], horizon=2),
    ),
]
chronos_with_volume = Chronos2Adapter.from_pretrained(
    device="cpu",
    past_covariates=["market.volume"],
)
feature_report = run(
    dataset=dataset,
    models=[chronos_with_volume],
    target="market.close",
    scenarios=feature_scenarios,
)
```

Несовпадающие индексы признаков вызывают ошибку. Будущие значения признаков в адаптер не передаются.

### Новости в Aurora

Aurora может использовать числовую историю вместе с заголовками новостей. В этом примере таблица новостей создаётся явно, а два адаптера используют один загруженный объект модели:

```python
from aurora import load_model
from forecast_benchmark.adapters import AuroraAdapter

news = pd.DataFrame({
    "published_at": [at[0], at[1], at[2]],
    "headline": ["Company update", "Earnings released", "New product announced"],
})
text_dataset = Dataset(
    tables={"market": market, "news": news},
    time_columns={"market": "close_at", "news": "published_at"},
)
text_scenarios = [
    Scenario(
        name="with_news",
        history_windows={
            "market.close": timedelta(days=30),
            "news.headline": timedelta(days=7),
        },
        steps=rolling(start_date=at[1], end_date=at[4], horizon=2),
    ),
]
shared_model = load_model(device="cpu")
aurora_numeric = AuroraAdapter(shared_model, name="aurora_numeric")
aurora_text = AuroraAdapter(
    shared_model,
    name="aurora_text",
    headlines=("news", "headline"),
)
text_report = run(
    dataset=text_dataset,
    models=[aurora_numeric, aurora_text],
    target="market.close",
    scenarios=text_scenarios,
)
```

Все адаптеры шага получают одинаковую разрешённую историю. Конфигурация адаптера определяет, какие её поля используются. В примере `aurora_text` читает заголовки, опубликованные не позже отсечки.