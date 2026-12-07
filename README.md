# stocks-benchmark-ultima

Бэктест прогнозных моделей на временных рядах. Модели получают историю до отсечки, а прогнозы, факты и оценки возвращаются в таблицах pandas.

## Установка

Нужен Python 3.11 или новее. Команды для Linux и macOS. Если репозиторий уже клонирован, из его корня начните с `python3 --version`.

```sh
git clone git@github.com:C0ntrolDev/stocks-benchmark-ultima.git
cd stocks-benchmark-ultima
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Для клонирования по SSH нужен доступ к репозиторию на GitHub. Если `python3` указывает на версию ниже 3.11, используйте установленный Python 3.11 или новее, например `python3.11 -m venv .venv`. В PowerShell используйте `py -3.11 -m venv .venv` и `& .\.venv\Scripts\Activate.ps1`.

`pip install -e .` устанавливает ядро, NumPy и pandas. Этого достаточно для базовых адаптеров и офлайн-тестов. Для реальной модели добавьте её extra в том же окружении.

```sh
python -m pip install -e '.[chronos]'    # Chronos2Adapter
python -m pip install -e '.[aurora]'     # AuroraAdapter
python -m pip install -e '.[timesfm]'    # TimesFM3Adapter
python -m pip install -e '.[timestral]'  # TimestralAdapter
```

Для установки `timestral` pip использует Git. У SDK могут быть свои требования к версии Python. Для первой загрузки весов обычно нужен доступ к сети. Для CUDA нужны совместимая сборка PyTorch и драйвер NVIDIA.

## Первый прогон с `run()`

Дальнейшие примеры продолжают этот прогон.

```python
from datetime import timedelta
import pandas as pd

from stocks_benchmark_ultima import Dataset, Scenario, rolling, run
from stocks_benchmark_ultima.adapters import LastValueAdapter, LinearTrendAdapter

dates = pd.to_datetime([
    "2025-02-05", "2025-02-06", "2025-02-07",
    "2025-02-10", "2025-02-11",
])
market = pd.DataFrame({"at": dates, "close": [100.0, 102.0, 101.0, 105.0, 107.0]})
dataset = Dataset({"market": market}, {"market": "at"})

scenarios = [Scenario(
    "two_steps",
    steps=rolling(cutoffs=dates[1:3], steps_ahead=2, target_dates="last"),
    history_windows={"market.close": timedelta(days=30)},
)]
models = [LastValueAdapter(), LinearTrendAdapter()]
report = run(dataset, models, "market.close", scenarios)

print(report.predictions)
print(report.actuals)
print(report.metrics)
```

В примере `rolling` оценивает вторую следующую строку после каждой отсечки. Перед первым `predict()` проверяются все сценарии, даты, факты и схемы.

| Сигнатура | Описание |
| --- | --- |
| `run(dataset, models, anchor, scenarios=(), *, actuals=None, metrics=None, strict_metrics=True) -> Report` | Принимает `Dataset`, непустые наборы моделей и сценариев и одну полную ссылку `anchor`. Таблица `anchor` задаёт временную ось. `actuals` строит факты, `metrics` задаёт метрики, `strict_metrics` управляет проверкой их совместимости. |

## Scenario и rolling

| Сигнатура | Описание |
| --- | --- |
| `Scenario(name, cutoff=None, forecast_dates=None, history_windows={}, steps=None)` | `name` уникально в прогоне. Передайте `cutoff` и `forecast_dates` для одного шага или `steps` со списком `ForecastStep` либо результатом `rolling()`. `history_windows` задаёт положительную длительность или число строк для каждой ссылки `таблица.столбец`. |
| `ForecastStep(cutoff, forecast_dates)` | Отсечка и непустая упорядоченная последовательность уникальных дат прогноза. Даты идут после отсечки и существуют в `anchor`. Отсечки шагов уникальны в сценарии. |
| `rolling(*, steps_ahead, cutoffs=None, start_date=None, end_date=None, target_dates="all")` | Берёт `steps_ahead` следующих строк `anchor`. Передайте уникальные `cutoffs` или обе границы периода включительно. `target_dates="all"` включает весь горизонт, `"last"` оставляет последнюю дату. |

```python
from stocks_benchmark_ultima import ForecastStep

explicit = Scenario(
    "explicit",
    steps=[ForecastStep(dates[1], [dates[2]]), ForecastStep(dates[2], [dates[4]])],
    history_windows={"market.close": 30},
)
print(run(dataset, models, "market.close", [explicit]).metrics)
```

## Dataset и History

| Сигнатура | Описание |
| --- | --- |
| `Dataset(tables, time_columns)` | Принимает словарь именованных `pd.DataFrame` и отображение имён таблиц на их столбцы времени. Сортирует таблицы по времени. |
| `dataset.slice(cutoff, history_windows) -> History` | Возвращает ряды с независимыми индексами. `timedelta` или `pd.Timedelta` задаёт окно `(cutoff - duration, cutoff]`. Положительное целое `k` выбирает до `k` последних существующих строк соответствующей таблицы на момент отсечки включительно. |
| `history.series(ref) -> pd.Series` | Возвращает копию ряда по ссылке `ref` из `history.fields`. Наличие поля можно проверить через `ref in history`. |
| `table(name) -> pd.DataFrame` | Копия таблицы `name`, отсортированная по времени. |
| `row_at(table, timestamp) -> pd.Series \| None` | Копия строки с точной меткой `timestamp`. При `timestamp=None` возвращает `None`. |
| `rows_at(table, dates) -> pd.DataFrame` | Копии строк в порядке переданных `dates`. Каждая запрошенная метка должна существовать. |
| `window(table, *, after=None, through=None) -> pd.DataFrame` | Копия строк в интервале `(after, through]`. `None` снимает соответствующую границу. |

Под «датой прогноза» здесь понимается полная временная метка `pd.Timestamp`, а не календарный день. Точное чтение не округляет её до миллисекунд: даже разница в одну наносекунду означает другую метку. Метки с часовыми поясами могут обозначать один и тот же момент; метки с поясом и без него несовместимы. Для `anchor` и чтения фактов по точным меткам время в таблице должно быть уникальным.

### ForecastRequest

`ForecastRequest` содержит `scenario`, `cutoff`, `anchor` и выбранные `forecast_dates`. `future_index` содержит только метки существующих строк `anchor` после отсечки до последней даты прогноза включительно. `context_end` — время последней строки к отсечке или `None`.

## Базовые адаптеры

Готовые адаптеры импортируются из `stocks_benchmark_ultima.adapters`. `name` уникально в прогоне, `series` задаёт поле из `history_windows` (по умолчанию `anchor`), `output_col` — имя числового прогноза.

| Сигнатура | Описание |
| --- | --- |
| `LastValueAdapter(name="last_value", *, series=None, output_col="prediction")` | Повторяет последнее непустое значение. |
| `MeanAdapter(window_size=None, name="mean", *, series=None, output_col="prediction")` | Повторяет среднее по последним `window_size` наблюдениям или по всему окну при `None`. |
| `MedianAdapter(window_size=None, name="median", *, series=None, output_col="prediction")` | Повторяет медиану по тому же правилу `window_size`. |
| `LinearTrendAdapter(name="linear_trend", *, series=None, output_col="prediction")` | Продолжает линейный тренд по существующим наблюдениям. При одном наблюдении прогноз постоянный. |

Среднее, медиана и линейный тренд требуют непустой числовой ряд с конечными значениями и уникальными метками. Для тренда ряд должен заканчиваться в `request.context_end`.

## Преобразование прогнозов

| Сигнатура | Описание |
| --- | --- |
| `Adapter(name, output_schema)` | Базовый класс со схемой имён колонок и типов Python, например `{"prediction": float, "is_up": bool}`. |
| `predict(history, request, /) -> pd.DataFrame` | Принимает ограниченную историю и `ForecastRequest`. Возвращает `target_at` и объявленные колонки с одной строкой на каждую дату из `request.forecast_dates`. |
| `wrap(adapter) -> Adapter` | Даёт методы преобразования стороннему адаптеру с `name`, `output_schema` и `predict()`. |
| `named(name) -> Adapter` | Меняет имя модели в отчёте. Задайте разные имена ветвям, если запускаете их вместе. |
| `rename(mapping=None, /, **kwargs) -> Adapter` | Переименовывает колонки. Передайте словарь `{"старое": "новое"}` позиционно или пары вида `prediction="price"`. |
| `select(*columns) -> Adapter` | Оставляет перечисленные выходные колонки в указанном порядке и исключает остальные. |
| `drop(*columns) -> Adapter` | Убирает перечисленные выходные колонки. Должна остаться хотя бы одна. |
| `derive(name, dtype, fn) -> Adapter` | Добавляет колонку `name` типа `dtype`. `fn(forecasts, history, request)` возвращает по одному значению на строку текущего прогноза в том же порядке, например в виде `pd.Series`. |

Преобразования создают новые адаптеры. `select()` и `drop()` принимают существующие уникальные имена и сохраняют `target_at`. Имена `model`, `scenario`, `cutoff` и `target_at` зарезервированы. Выходные значения проверяются по итоговой схеме.

```python
base = LinearTrendAdapter()
with_direction = base.derive(
    "is_up", bool,
    lambda forecasts, history, request: (
        forecasts["prediction"] > history.series(request.anchor).iloc[-1]
    ),
)
price_model = with_direction.drop("is_up").named("trend_price")
direction_model = with_direction.select("is_up").named("trend_direction")
```

`price_model` оставляет числовой прогноз для MAE. В `direction_model` вызов `select("is_up")` оставляет логическую колонку для Accuracy и исключает `prediction`.

## Модельные SDK

Установите extra из раздела «Установка». Конструкторы принимают готовую модель первым аргументом. Для загрузки весов используйте `from_pretrained()`.

| Сигнатура | Описание |
| --- | --- |
| `Chronos2Adapter.from_pretrained(*, model_id="amazon/chronos-2", device="cpu", name="chronos2", past_covariates=(), series=None, output_col="prediction", quantiles=None)` | Загружает веса по `model_id`. `quantiles` задаёт уровни или соответствие уровней именам колонок. `device` принимает `"cpu"`, `"cuda"`, `"cuda:N"` или `"auto"` для выбора доступной CUDA либо CPU. |

`past_covariates` у Chronos-2, TimesFM 3 и Timestral задаёт числовые поля из `history_windows` с метками целевого ряда. У Aurora `headlines=("news", "headline")` читает текст из окна `news.headline`.

```python
from stocks_benchmark_ultima.adapters import Chronos2Adapter

chronos = Chronos2Adapter.from_pretrained(
    device="auto",
    quantiles={0.1: "q10", 0.5: "median", 0.9: "q90"},
)
print(run(dataset, [chronos], "market.close", scenarios, metrics={}).predictions)
```

`metrics={}` пропускает оценку. Для оценки квантилей используйте `PinballLoss`.

## Actuals

По умолчанию `run()` использует `Actuals().column(anchor, name="actual")`. Факты строятся один раз на шаг для всех моделей.

| Сигнатура | Описание |
| --- | --- |
| `Actuals()` | Создаёт построитель с пустой `schema`. Для передачи в `run()` добавьте хотя бы одну итоговую колонку. |
| `column(ref, *, name=None, dtype=float) -> Actuals` | Читает поле из таблицы, указанной в `ref`, по точным временным меткам прогноза. Это может быть любая таблица `Dataset`, не только `anchor`; в ней должны существовать строки с каждой такой меткой. `name` по умолчанию равно полной ссылке `ref`, `dtype` задаёт проверяемый тип Python. |
| `derive(name, dtype, fn) -> Actuals` | Добавляет колонку `name` типа `dtype`. `fn(facts, truth)` получает текущие факты с `target_at` и `TruthContext` и возвращает по одному значению на строку в том же порядке. |
| `rename(mapping=None, /, **kwargs) -> Actuals` | Переименовывает колонки через позиционный словарь или пары вида `price="actual"`. |
| `select(*columns) -> Actuals` | Оставляет указанные колонки фактов в переданном порядке и исключает остальные. |
| `drop(*columns) -> Actuals` | Убирает указанные колонки фактов. |

Преобразования создают новые построители и сохраняют `target_at`.

```python
from stocks_benchmark_ultima import Actuals

base_facts = Actuals().column("market.close", name="price")
extended_facts = (
    base_facts
    .derive("change", float,
            lambda facts, truth: facts["price"] - truth.cutoff_row["close"])
    .derive("is_up", bool, lambda facts, truth: facts["change"] > 0)
)
direction_facts = extended_facts.select("is_up")
combined_facts = extended_facts.drop("change").rename(price="actual")
```

`combined_facts` содержит `actual` для MAE и `is_up` для Accuracy. Для повторной оценки направления `select("is_up")` исключает `price` и `change`.

### TruthContext

`TruthContext` даёт доступ к `scenario`, `request` и `dataset`. Свойства ниже читают строки таблицы `anchor`.

- `cutoff_row` — последняя строка к отсечке включительно или `None`, если такой строки нет.
- `target_rows` — строки на `request.forecast_dates` в заданном сценарием порядке.
- `future_rows` — все строки после отсечки до самой поздней даты прогноза включительно.

## Базовые метрики

`metrics` сопоставляет имя с вызываемым объектом. По умолчанию используется `{"mae": MAE()}`. Оценка считается для каждой пары модели и сценария.

| Сигнатура | Описание |
| --- | --- |
| `MAE(pred="prediction", actual="actual")` | Средняя абсолютная ошибка между двумя числовыми колонками. |
| `MSE(pred="prediction", actual="actual")` | Средняя квадратичная ошибка между двумя числовыми колонками. |
| `Accuracy(pred="direction", actual="direction")` | Доля совпадений значений. Колонки должны иметь одинаковый объявленный тип. |
| `BrierScore(pred="prob_up", actual="is_up")` | Средняя квадратичная ошибка вероятности события типа `float` относительно факта `bool` или `int` со значениями 0 и 1. |
| `PinballLoss(quantiles, actual="actual")` | Средняя ошибка квантильного прогноза по строкам и уровням. `quantiles` задаёт отображение уровней на числовые колонки прогноза, например `{0.1: "q10", 0.9: "q90"}`. Факт тоже числовой. |

### Accuracy для направления

В `Accuracy("is_up", "is_up")` первый аргумент `pred` — имя колонки прогноза, второй `actual` — имя колонки факта. Имена могут различаться.

```python
from stocks_benchmark_ultima import Accuracy, MAE

report = run(
    dataset, [price_model, direction_model], "market.close", scenarios,
    actuals=combined_facts,
    metrics={"mae": MAE(), "direction": Accuracy(pred="is_up", actual="is_up")},
    strict_metrics=False,
)
print(report.metrics)
```

`strict_metrics=False` пропускает несовместимые пары. Здесь MAE оценивает `price_model`, а Accuracy — `direction_model`. Для каждой метрики нужна хотя бы одна подходящая модель и корректная схема фактов.

### Evaluation и своя метрика

| Сигнатура | Описание |
| --- | --- |
| `metric(evaluation) -> Any` | `Evaluation` содержит прогнозы и факты для одной модели и сценария, их схемы и исходный `dataset`. Результат метрики сохраняется как есть в колонке `report.metrics["value"]` с типом `object`. Можно вернуть, например, число, словарь или `pd.DataFrame`. `None` вызывает ошибку. Вещественные числа и `Decimal` должны быть конечными. Встроенные метрики возвращают `float`. |
| `validate(pred_schema, actual_schema)` | Необязательный метод метрики для проверки схем до вызова моделей. |
| `evaluation.steps() -> Iterator[EvaluationStep]` | Восстанавливает по порядку отсечек `request`, `history`, прогнозы и факты. `realized` содержит строки `anchor` после отсечки до последней даты прогноза включительно. |

## Report

- `predictions` — ключи `model`, `scenario`, `cutoff`, `target_at` и объединение всех выходных колонок. Колонка, которую модель не объявляет, пуста в её строках.
- `actuals` — ключи `scenario`, `cutoff`, `target_at` и колонки построителя фактов. Эти три ключа связывают прогнозы с фактами.
- `metrics` — колонки `model`, `scenario`, `anchor`, `metric`, `value` и `n_scored`. `n_scored` — число оценённых строк модели в сценарии.
- `schemas`, `actuals_schema` — словарь схем по именам моделей и схема фактов.

## Повторная оценка с `evaluate()`

| Сигнатура | Описание |
| --- | --- |
| `evaluate(predictions, *, dataset, anchor, scenarios, actuals=None, metrics=None, schemas=None, strict_metrics=True) -> pd.DataFrame` | Принимает сохранённые прогнозы и параметры прогона, заново строит факты и возвращает метрики. Передайте `report.schemas` для сохранения типов. При `schemas=None` типы выводятся из значений. |

```python
from stocks_benchmark_ultima import evaluate

scores = evaluate(
    report.predictions,
    dataset=dataset, anchor="market.close", scenarios=scenarios,
    schemas=report.schemas, actuals=direction_facts,
    metrics={"direction": Accuracy(pred="is_up", actual="is_up")},
    strict_metrics=False,
)
print(scores)
```

## Проверка

```sh
.venv/bin/python -m unittest discover -s tests -v
git diff --check
```

Офлайн-тесты проверяют ядро, интеграции с SDK через заглушки и правила выбора устройства в тестовом окружении.
