# forecast-benchmark

Сравнение прогнозных моделей на исторических сценариях. Один прогон оценивает одну цель в её исходных единицах. Сценарии задают отсечку, точные даты и разрешённые окна истории каждого поля.

## Установка

```sh
pip install -e .
# Только для соответствующих моделей:
pip install -e '.[chronos,aurora]'
pip install -e '.[timestral]'
pip install -e '.[timesfm]'
```

Для CUDA установи подходящую сборку [PyTorch](https://pytorch.org/get-started/locally/) в то же окружение. Ядру нужны только NumPy и pandas.

## Минимальный пример

```python
from datetime import timedelta
import pandas as pd
from forecast_benchmark import Dataset, Scenario, run
from forecast_benchmark.adapters import LastValueAdapter, LinearTrendAdapter

at = pd.to_datetime(["2025-02-03", "2025-02-04", "2025-02-05"])
market = pd.DataFrame({"close_at": at, "close": [100, 102, 105]})
dataset = Dataset({"market": market}, {"market": "close_at"})
scenarios = [
    Scenario(
        name="monday",
        cutoff=at[0],
        forecast_dates=[at[2]],
        history_windows={"market.close": timedelta(days=30)},
    ),
    Scenario(
        name="tuesday",
        cutoff=at[1],
        forecast_dates=[at[2]],
        history_windows={"market.close": timedelta(days=7)},
    ),
]
report = run(dataset, [LastValueAdapter(), LinearTrendAdapter()],
             target="market.close", scenarios=scenarios)
print(report.predictions)
print(report.metrics)
```

Окна задаются полными ссылками `таблица.колонка`. В адаптер попадают только эти поля в `(cutoff - duration, cutoff]`; `history.series(ref)` возвращает копию Series с индексом времени. Разные поля сохраняют независимые окна и индексы. `time_columns` задаются только Dataset. Цель и расписание больше не передаются через `targets`, `forecasts` и общие окна `run()`.

Точная семантика шагов, проверки и контракт ответа описаны в [SPEC.md](SPEC.md). В частности, промежуточные шаги SDK соответствуют существующим строкам цели; библиотека не создаёт календарь и не восстанавливает отсутствующие строки.

## Четыре конфигурации на общих сценариях

```python
from datetime import timedelta
from forecast_benchmark import Dataset, Scenario, run
from forecast_benchmark.adapters import (
    AuroraAdapter, Chronos2Adapter, LastValueAdapter, resolve_device,
)

# market и news уже загружены и относятся к нужной акции.
dataset = Dataset(
    {"market": market, "news": news},
    {"market": "close_at", "news": "published_at"},
)
scenarios = [Scenario(
    name="close_30d",
    cutoff=monday_close,
    forecast_dates=[wednesday_close],
    history_windows={
        "market.close": timedelta(days=30),
        "market.volume": timedelta(days=30),
        "news.headline": timedelta(days=7),
    },
)]
device = resolve_device("auto")  # cpu, cuda или cuda:N можно задать явно.
chronos = Chronos2Adapter.from_pretrained(
    device=device, past_covariates=["market.volume"],
)
# Для разделения одних весов используем готовый объект SDK из загрузчика.
from aurora import load_model
shared_model = load_model(device=device)
aurora_numeric = AuroraAdapter(shared_model, name="aurora_numeric")
aurora_text = AuroraAdapter(
    shared_model, name="aurora_text", headlines=("news", "headline"),
)
report = run(dataset, [LastValueAdapter(), chronos, aurora_numeric, aurora_text],
             target="market.close", scenarios=scenarios)
```

Обычная загрузка адаптера — `from_pretrained(device=...)`. В примере разделения весов Aurora используется продвинутый конструктор с готовой моделью: обёртки определяют её устройство и не перемещают веса. Для двух независимых загрузок можно создать каждую конфигурацию через `from_pretrained`.

Chronos прогнозирует единственную цель и может читать дополнительные исторические `past_covariates`. Их времена должны совпадать с историей цели по моментам времени, включая эквивалентные часовые пояса. Несовместимые окна дают ошибку до вызова SDK. Признаки не появляются в выходе.

Timestral подключается таким же способом к подготовленным выше `dataset` и `scenarios`:

```python
from forecast_benchmark.adapters import TimestralAdapter

timestral = TimestralAdapter.from_pretrained(
    model_id="mistralai/Timestral-209M", device="auto", revision="main",
    past_covariates=["market.volume"],
)
report = run(dataset, [timestral], target="market.close", scenarios=scenarios)
```

Для воспроизводимости замени `revision="main"` на SHA ревизии весов Hugging Face. `cache_dir` задаёт кэш, `local_files_only=True` разрешает загрузку только локальных файлов. Extra `timestral` закрепляет SDK из [официального GitHub](https://github.com/mistralai/timestral/tree/a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff); ревизия SDK и ревизия весов независимы. Адаптер возвращает медиану одной цели с такими же требованиями к историческим признакам, как Chronos. SDK сам размещает входы на устройстве модели и ограничивает контекст последними 32768 наблюдениями; сохраняются его стандартные симметричное усреднение и ограничение неотрицательного прогноза для неотрицательной истории. Настоящий инференс Timestral на CPU/CUDA в тестах не запускался.

`resolve_device("auto")` выбирает CUDA при доступности PyTorch, иначе CPU. Явные `cuda` и `cuda:N` не переключаются на CPU при ошибке. Bare `cuda` означает текущее устройство CUDA. Aurora проверяет фактическое устройство модели; числовые входы и токены текста используют его, результаты возвращаются на CPU. Числовая и текстовая конфигурации могут разделять веса только на одном устройстве. [MODELS.md](MODELS.md) содержит детали загрузки и интеграций.

`report.predictions` включает `model`, `scenario`, `cutoff`, `target_at`, `target`, `prediction`, `actual`. `report.metrics` группирует по модели, сценарию и цели. Для повторной оценки без инференса:

```python
from forecast_benchmark import evaluate, mae, mse
scores = evaluate(report.predictions, metrics={"mae": mae, "mse": mse})
```

## TimesFM-3

После установки extra `timesfm` можно использовать ранее подготовленные `dataset` и `scenarios`:

```python
from forecast_benchmark.adapters import TimesFM3Adapter

timesfm = TimesFM3Adapter.from_pretrained(
    model_id="google/timesfm-3.0-pytorch",
    device="cuda:0",
)
report = run(dataset, [timesfm], target="market.close", scenarios=scenarios)
```

`device="auto"` выбирает доступное устройство; `revision`, `cache_dir` и `local_files_only` управляют загрузкой весов. `TimesFM3Adapter(forecaster)` принимает уже загруженный `timesfm3.TimesFM3Forecaster`. Дополнительные исторические числовые поля задаются через `past_covariates=["market.volume"]` и должны присутствовать в окнах сценария с теми же timestamps, что цель.

Используется PyTorch API пакета `timesfm[torch]==3.0.2`. Адаптер возвращает медианный прогноз одной цели. SDK сам размещает входы на устройстве модели и ограничивает контекст последними 15360 наблюдениями. Сохраняются настройки обычного `TimesFM3Forecaster`: сортировка квантилей включена, симметричное усреднение и принудительная неотрицательность выключены. Это не настройки `TimesFM3Evaluator` для бенчмарков.

Скачиваемые веса TimesFM-3 имеют [лицензию для некоммерческого, непроизводственного использования](https://huggingface.co/google/timesfm-3.0-pytorch/blob/main/LICENSE). Тесты адаптера работают с заглушками; запуск с настоящими весами на CPU/CUDA не проверялся.

## Офлайн-проверки

```sh
.venv/bin/python -m unittest discover -s tests -v
git diff --check
```

Тесты используют синтетические данные и заглушки SDK, включая проверки переноса чисел и текста на CUDA, владения устройством модели и загрузки один раз. Они не требуют PyTorch, GPU, сети или весов и не подтверждают настоящий GPU-инференс.
