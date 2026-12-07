# forecast-benchmark

`forecast-benchmark` сравнивает прогнозные модели на исторических данных. Один прогон использует общую временную ось `anchor`, передаёт моделям только доступную на момент отсечки историю, отдельно строит факты и возвращает прогнозы, факты и оценки в таблицах pandas. Модели могут возвращать числа, квантили и другие типизированные значения.

## Установка

Требуется Python 3.11 или новее. Из корня репозитория выполните `python -m pip install -e .`. Для ядра и базовых адаптеров достаточно NumPy и pandas. Модельные SDK подключаются через дополнительные зависимости `chronos`, `aurora`, `timestral` и `timesfm`. Например, `python -m pip install -e '.[chronos,timesfm]'`. Настройки адаптеров описаны ниже.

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

Для распределений используйте `PinballLoss({0.1: "q0.1", 0.9: "q0.9"})`, а для вероятности бинарного события — `BrierScore(pred="prob_up", actual="is_up")`. Пользовательская метрика принимает `Evaluation` и возвращает одно конечное вещественное число. Полный контракт описан ниже.

## Данные и временная ось

`Dataset(tables, time_columns)` принимает словарь именованных `pd.DataFrame` и словарь `{имя_таблицы: имя_столбца_времени}`. Каждая таблица сортируется по своему столбцу времени. Полная ссылка на поле имеет вид `"market.close"` или `"news.headline"`: часть до первой точки — имя таблицы, остальная часть — имя столбца. В одном `run()` задаётся один `anchor`; временные метки его таблицы образуют ось прогона.

Метки времени должны преобразовываться в `pd.Timestamp`. Пропущенные метки и смешение временных зон в одном столбце времени запрещены. Отсечки, даты прогноза и соответствующие таблицы должны иметь совместимые временные зоны. Дубликаты времени допустимы в вспомогательных таблицах истории. В таблице anchor метки должны быть уникальны; при точном чтении фактов из другой таблицы её метки тоже должны быть уникальны.

`history_windows` задаёт положительную длительность для **каждого поля отдельно**. `dataset.slice(cutoff, history_windows)` возвращает `History`: в каждом ряду остаются наблюдения с временем в интервале `(cutoff - duration, cutoff]`. Например:

```python
from datetime import timedelta
import pandas as pd
from forecast_benchmark import Dataset

windows = {
    "market.close": timedelta(days=30),
    "news.headline": timedelta(days=3),
}
news = pd.DataFrame({
    "published_at": ["2025-02-05", "2025-02-07"],
    "headline": ["Первый заголовок", "Второй заголовок"],
})
dataset_with_news = Dataset(
    {"market": market, "news": news},
    {"market": "close_at", "news": "published_at"},
)
history = dataset_with_news.slice("2025-02-07", windows)
close = history.series("market.close")
print(history.fields)
```

Ряды имеют независимые временные индексы и длины. `history.series(ref)` возвращает копию; доступны также `history.fields` и проверка `ref in history`. Поле, которого нет в `history_windows`, адаптеру недоступно. Для базовых адаптеров нужно включить в окна прогнозируемый ряд.

Для чтения данных вне адаптера есть `dataset.table(name)` (отсортированная копия), `row_at(table, timestamp)`, `rows_at(table, dates)` (точные строки в порядке запрошенных дат) и `window(table, after=..., through=...)` (интервал `(after, through]`). `row_at(..., None)` возвращает `None`. Эти методы возвращают копии данных; `rows_at` требует наличия каждой запрошенной строки.

## Сценарии и шаги прогноза

У каждого `Scenario` есть уникальное имя и словарь `history_windows`. Шаги можно задать одной отсечкой, списком `ForecastStep` или через `rolling`:

```python
from datetime import timedelta
from forecast_benchmark import ForecastStep, Scenario, rolling

windows = {"market.close": timedelta(days=30)}

one = Scenario(
    "one", cutoff="2025-02-07", forecast_dates=["2025-02-10", "2025-02-11"],
    history_windows=windows,
)
explicit = Scenario(
    "explicit",
    steps=[
        ForecastStep("2025-02-06", ["2025-02-07"]),
        ForecastStep("2025-02-07", ["2025-02-11"]),
    ],
    history_windows=windows,
)
automatic = Scenario(
    "automatic",
    steps=rolling(
        start_date="2025-02-05", end_date="2025-02-07",
        steps_ahead=2, target_dates="all",
    ),
    history_windows=windows,
)
```

`rolling` также принимает явный список `cutoffs=[...]`. Для каждой отсечки он отсчитывает `steps_ahead` **следующих строк anchor**, а не календарных дней. `target_dates="all"` оценивает все эти строки; `"last"` оценивает только последнюю. Период выбирает существующие метки anchor между `start_date` и `end_date` включительно. Если для любой отсечки не хватает будущих строк, прогон завершается ошибкой до первого вызова модели.

В `ForecastStep` даты должны быть уникальными, идти после отсечки и существовать в anchor. Их порядок определяет порядок точек прогноза; `future_index` при этом содержит существующие строки anchor после отсечки до самой поздней даты прогноза в хронологическом порядке. Он содержит только метки времени, без значений. `ForecastRequest.context_end` — время последней строки anchor не позднее отсечки либо `None`, если такой строки нет.

`run()` заранее проверяет имена сценариев, схемы моделей, расписание, даты и построенные факты для **всех** шагов. Ошибка в позднем шаге обнаруживается до вызова `predict()` у любой модели. Во время прогона `History` ограничена отсечкой; будущие значения доступны построителю фактов и метрикам.

## Готовые адаптеры

Все готовые адаптеры находятся в `forecast_benchmark.adapters`. По умолчанию они читают `request.anchor`, возвращают числовую колонку `prediction` и принимают `name`, `series="table.column"` и `output_col` для изменения этих настроек. При `series` нужно указать это поле в `history_windows`. Имена моделей в одном прогоне должны быть уникальны.

| Адаптер | Что прогнозирует | Особенности |
| --- | --- | --- |
| `LastValueAdapter` | Последнее непустое значение ряда | Повторяет его для всех дат прогноза. |
| `MeanAdapter(window_size=None)` | Среднее доступной истории | `window_size` ограничивает число последних наблюдений после ограничения исторического окна. |
| `MedianAdapter(window_size=None)` | Медиану доступной истории | Работает с тем же правилом `window_size`. |
| `LinearTrendAdapter` | Продолжение линейного тренда методом наименьших квадратов | Шаги считаются по строкам наблюдений. При одном наблюдении прогноз постоянный. |
| `Chronos2Adapter` | Прогноз Chronos-2 | Поддерживает квантили и выровненные исторические ковариаты. |
| `AuroraAdapter` | Прогноз по выборке траекторий Aurora | Поддерживает квантили и необязательные заголовки новостей из истории. |
| `TimesFM3Adapter` | Прогноз TimesFM 3 | Поддерживает квантили и выровненные исторические ковариаты. |
| `TimestralAdapter` | Прогноз Timestral | Поддерживает квантили и выровненные исторические ковариаты. |

Числовые адаптеры ожидают непустую конечную историю. `LastValueAdapter` пропускает пропущенные значения в поиске последнего наблюдения; остальные перечисленные адаптеры не удаляют некорректные числовые точки молча. `LinearTrendAdapter` и SDK-адаптеры продолжают ряд на оси anchor: история целевого поля должна заканчиваться в `context_end`, а её временные метки должны быть уникальными и возрастающими. Это важно при выборе `series` из другой таблицы. `MeanAdapter` и `MedianAdapter` не требуют такого совпадения временных меток.

### Адаптеры модельных SDK

SDK-адаптеры принимают уже созданный объект модели в конструкторе либо загружают его один раз через `from_pretrained(...)`:

```python
from forecast_benchmark.adapters import Chronos2Adapter

model = Chronos2Adapter.from_pretrained(
    model_id="amazon/chronos-2",
    device="auto",
    quantiles={0.1: "q10", 0.5: "median", 0.9: "q90"},
)
```

Передача готового объекта полезна, если загрузкой весов управляет вызывающий код. `device="auto"` выбирает CUDA при её доступности через PyTorch, иначе CPU; явные значения — `"cpu"`, `"cuda"`, `"cuda:N"`. Ошибка загрузки или выполнения на GPU не вызывает автоматического повтора на CPU. Aurora проверяет, что указанное устройство совпадает с устройством переданной модели, и не перемещает её сама.

`quantiles` можно задать последовательностью уровней, например `[0.1, 0.9]` (колонки `q0.1`, `q0.9`), или словарём `{0.1: "low", 0.9: "high"}`. Уровни строго между 0 и 1. Без параметра `quantiles` адаптер возвращает одну колонку `prediction`: медиану для Chronos-2, Aurora и Timestral, стандартный прогноз SDK для TimesFM 3. Timestral поддерживает уровни 0.01, 0.05, 0.1–0.9 с шагом 0.05 и 0.95, 0.99; TimesFM 3 — 0.1–0.9 с шагом 0.1. Chronos-2 и Aurora принимают произвольные допустимые уровни.

Для `Chronos2Adapter`, `TimesFM3Adapter` и `TimestralAdapter` параметр `past_covariates=("market.volume", ...)` задаёт только исторические числовые ковариаты. Их нужно включить в `history_windows`; их временные метки должны совпадать с метками целевого ряда. Ковариаты не могут включать сам целевой ряд. `AuroraAdapter(headlines=("news", "headline"))` получает текст из ограниченной истории поля `news.headline`; оно тоже должно быть указано в `history_windows`.

## Собственный адаптер и преобразования

Публичный контракт модели — `name`, `output_schema` и `predict(history, request)`. Можно наследоваться от `Adapter` или реализовать `ForecastAdapter`. Ответ `predict()` — `pd.DataFrame` с ровно одной строкой на каждую дату `request.forecast_dates`, колонкой `target_at` и всеми заявленными выходными колонками. Порядок строк допускается произвольный; прогон сопоставит их по `target_at`.

```python
import pandas as pd
from forecast_benchmark import Adapter

class ConstantAdapter(Adapter):
    def __init__(self, value: float, name: str = "constant") -> None:
        super().__init__(name, {"prediction": float})
        self.value = value

    def predict(self, history, request) -> pd.DataFrame:
        return pd.DataFrame({
            "target_at": request.forecast_dates,
            "prediction": [self.value] * len(request.forecast_dates),
        })
```

`request` содержит `scenario`, `cutoff`, `anchor`, `forecast_dates`, `future_index`, `context_end`. `output_schema` — отображение имени каждой выходной колонки на тип Python, например `{"prediction": float, "is_up": bool}`. `float` допускает конечные вещественные значения, `int` — целые без `bool`, `bool` — логические значения; для остальных типов используется проверка принадлежности типу. Пропущенные значения не допускаются. Имена `model`, `scenario`, `cutoff`, `target_at` зарезервированы. Колонки и типы проверяются для каждого ответа.

Методы `Adapter.named()`, `rename()`, `select()`, `drop()` и `derive()` возвращают новые обёртки, поэтому от одного адаптера можно построить несколько конфигураций. `derive(name, dtype, fn)` вызывает `fn(points, history, request)` и ожидает одномерную последовательность с одним значением на каждую строку. Для стороннего объекта, реализующего `ForecastAdapter`, используйте `wrap(adapter)`, чтобы получить те же методы.

## Факты и дополнительные выходы

По умолчанию `run()` берёт точные значения anchor на датах прогноза в колонку фактов `actual` типа `float`. Для другой цели создайте `Actuals`. Пример в разделе «Прогноз направления и повторная оценка» добавляет логическую колонку `is_up` к прогнозу и фактам.

`Actuals.column(ref, name=..., dtype=...)` читает точные строки соответствующей таблицы на `forecast_dates`. `Actuals.derive(name, dtype, fn)` получает текущую таблицу фактов и `TruthContext`. `truth.cutoff_row` — последняя существующая строка anchor не позднее отсечки, `truth.target_rows` — строки anchor на оцениваемых датах, `truth.future_rows` — все строки anchor после отсечки до последней оцениваемой даты. `TruthContext.dataset` также позволяет построителю фактов читать другие таблицы. Если строк до отсечки нет, `cutoff_row` равен `None`.

У `Actuals` также есть `rename()`, `select()` и `drop()` для создания новых конфигураций. Факты строятся по одному разу для каждого шага и проверяются до первого вызова модели. Они хранятся отдельно от прогнозов.

## Таблицы результата и `evaluate()`

`run()` возвращает `Report` с полями:

| Поле | Содержимое |
| --- | --- |
| `predictions` | Строки с ключами `model`, `scenario`, `cutoff`, `target_at` и объединением выходных колонок моделей. Для модели без некоторой колонки в ней стоит пропущенное значение. |
| `actuals` | Строки с ключами `scenario`, `cutoff`, `target_at` и колонками из `Actuals`. |
| `metrics` | Строки `model`, `scenario`, `anchor`, `metric`, `value`, `n_scored`. `n_scored` — число прогнозных точек модели в сценарии. |
| `schemas`, `actuals_schema` | Схемы выходов моделей и фактов. |

Прогноз и факт сопоставляются по тройке `scenario`, `cutoff`, `target_at`; `model` отличает прогнозы разных моделей. `evaluate(predictions, *, dataset, anchor, scenarios, actuals=None, metrics=None, schemas=None, strict_metrics=True)` пересчитывает факты и метрики без вызова моделей и возвращает только таблицу метрик. Пример есть в разделе «Прогноз направления и повторная оценка».

Если `schemas` не переданы, схема каждой модели выводится из её непустых значений. Переданные схемы надёжнее сохраняют исходные типы, особенно для колонок, которых нет у части моделей. Перед оценкой проверяются ключи, полнота дат и типы прогнозов.

## Метрики и контекст оценки

В `metrics={"имя": объект_метрики}` можно передать:

| Метрика | По умолчанию читает | Результат |
| --- | --- | --- |
| `MAE(pred="prediction", actual="actual")` | Числовые прогноз и факт | Средняя абсолютная ошибка. |
| `MSE(pred="prediction", actual="actual")` | Числовые прогноз и факт | Средняя квадратичная ошибка. |
| `Accuracy(pred="direction", actual="direction")` | Одинаково типизированные колонки | Доля совпадений. |
| `BrierScore(pred="prob_up", actual="is_up")` | Вероятность типа `float` и бинарный факт типа `bool` или `int` | Средняя квадратичная ошибка вероятности. |
| `PinballLoss({0.1: "q0.1", 0.9: "q0.9"}, actual="actual")` | Числовые квантили и факт | Средняя pinball loss по точкам и уровням. |

Если `metrics` не задан, используется `{"mae": MAE()}`. Имена метрик — непустые строки. Встроенные метрики проверяют совместимость схем заранее. При `strict_metrics=True` несовместимость метрики с любой моделью останавливает прогон. При `False` несовместимая пара модель–метрика пропускается, но каждая метрика должна подходить хотя бы одной модели; ошибки схемы фактов всё равно останавливают прогон.

Пользовательская метрика — вызываемый объект `fn(evaluation) -> float`. Он получает `Evaluation` для **одной модели и одного сценария** с полями `model`, `anchor`, `scenario`, `predictions_schema`, `actuals_schema`, `dataset`, `predictions`, `actuals`. Точки упорядочены по отсечке и дате. Возвращаемое значение должно быть конечным вещественным числом. Необязательный метод `validate(predictions_schema, actuals_schema)` позволяет проверить совместимость схем до вызова моделей.

Для вычислений по шагам используйте `evaluation.steps()`. Каждый `EvaluationStep` содержит `request`, ограниченную `history`, `predictions` и `actuals` текущей отсечки, `realized` (наблюдения таблицы anchor после отсечки до последней даты прогноза) и `dataset`. Шаги возвращаются в порядке отсечек. Метрика может использовать эти данные для расчёта показателя, зависящего от траектории или контекста.

## Проверка

```sh
.venv/bin/python -m unittest discover -s tests -v
git diff --check
```

Ядро и тесты работают офлайн. Интеграции с SDK и правила выбора устройства в тестовом окружении проверяются заглушками; этот прогон не проверяет загрузку реальных весов или качество моделей.
