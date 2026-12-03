from collections.abc import Iterable, Iterator, Mapping, Set
from dataclasses import dataclass
from math import isfinite
from typing import TypeAlias, TypeVar

import pandas as pd

from .contracts import ForecastAdapter, ForecastRequest, ForecastStep, Rolling, Scenario
from .dataset import (
    Dataset,
    _Actuals,
    _NumericValue,
    _check_finite_number,
    _convert_timestamp,
)
from .evaluation import Evaluation
from .metrics import Metric, mae


_PredictionRow: TypeAlias = tuple[str, str, pd.Timestamp, pd.Timestamp, str, _NumericValue, _NumericValue]
_MetricRow: TypeAlias = tuple[str, str, str, str, float, int]
_Item = TypeVar("_Item")

PREDICTION_COLUMNS: list[str] = ["model", "scenario", "cutoff", "target_at", "target", "prediction", "actual"]
METRIC_COLUMNS: list[str] = ["model", "scenario", "target", "metric", "value", "n_scored"]


@dataclass
class Report:
    """Hold individual predictions and metrics per model, scenario and target."""

    predictions: pd.DataFrame
    metrics: pd.DataFrame


def run(
    dataset: Dataset,
    models: Iterable[ForecastAdapter],
    target: str,
    scenarios: Iterable[Scenario] = (),
    metrics: Mapping[str, Metric] | None = None,
) -> Report:
    """Compare adapters on independently named, explicitly scoped scenarios."""
    if not isinstance(dataset, Dataset):
        raise ValueError("dataset: expected a Dataset")
    if not isinstance(target, str) or not all(target.partition(".")[::2]):
        raise ValueError("target: expected table.column")
    adapters = _convert_models_to_dict(models)
    functions = _resolve_metrics(metrics)
    scenarios = _convert_to_tuple(scenarios, "scenarios")
    if not scenarios:
        raise ValueError("scenarios: expected at least one Scenario")
    prepared = _prepare(dataset, target, scenarios)
    rows = []
    for scenario, request, actuals in prepared:
        history = dataset.slice(request.cutoff, scenario.history_windows)
        for name, adapter in adapters.items():
            label = f"Adapter {name!r}, scenario {request.scenario!r}, cutoff {request.cutoff}"
            try:
                response = adapter.predict(history, request)
                rows.extend(_convert_predictions_to_rows(name, response, request, actuals))
            except ValueError as exc:
                raise ValueError(f"{label}: {exc}") from exc
    predictions = pd.DataFrame(rows, columns=PREDICTION_COLUMNS)
    return Report(predictions, _evaluate(predictions, dataset, prepared, functions))


def _prepare(dataset: Dataset, target: str, scenarios: tuple[Scenario, ...]):
    names = set()
    target_times = dataset._target_times(target)
    prepared = []
    for scenario in scenarios:
        if not isinstance(scenario, Scenario):
            raise ValueError("scenarios: expected Scenario objects")
        if scenario.name in names:
            raise ValueError(f"Duplicate scenario name {scenario.name!r}")
        names.add(scenario.name)
        for step in _resolve_steps(dataset, target, target_times, scenario):
            table, _ = dataset._field(target)
            dataset._check_timezone(table, step.cutoff, target)
            dataset._history_bounds(step.cutoff, scenario.history_windows)
            actuals = dataset._actuals(target, step.forecast_dates)
            future, context_end = dataset._forecast_times(target, step.cutoff, step.forecast_dates)
            request = ForecastRequest(scenario.name, step.cutoff, target,
                                      step.forecast_dates, future, context_end)
            prepared.append((scenario, request, actuals))
    return prepared


def _resolve_steps(dataset: Dataset, target: str, target_times: pd.DatetimeIndex,
                   scenario: Scenario) -> tuple[ForecastStep, ...]:
    if not isinstance(scenario.steps, Rolling):
        return scenario.steps
    schedule = scenario.steps
    table, _ = dataset._field(target)
    if schedule.cutoffs is None:
        dataset._check_timezone(table, schedule.start_date, target)
        dataset._check_timezone(table, schedule.end_date, target)
        cutoffs = tuple(target_times[(target_times >= schedule.start_date)
                                     & (target_times <= schedule.end_date)])
    else:
        cutoffs = schedule.cutoffs
    if not cutoffs:
        raise ValueError(f"Scenario {scenario.name!r}: rolling has no cutoffs")
    steps = []
    for cutoff in cutoffs:
        dataset._check_timezone(table, cutoff, target)
        try:
            first = target_times.searchsorted(cutoff, side="right")
        except TypeError as exc:
            raise ValueError(f"Scenario {scenario.name!r}: incompatible cutoff {cutoff}") from exc
        dates = tuple(target_times[first:first + schedule.horizon])
        if len(dates) != schedule.horizon:
            raise ValueError(f"Scenario {scenario.name!r}, cutoff {cutoff}: "
                             f"need {schedule.horizon} future target rows, found {len(dates)}")
        steps.append(ForecastStep(cutoff, dates))
    return tuple(steps)


def evaluate(
    predictions: pd.DataFrame, *, dataset: Dataset, scenarios: Iterable[Scenario],
    metrics: Mapping[str, Metric] | None = None
) -> pd.DataFrame:
    """Recompute scenario metrics with the original data and scenario context."""
    if not isinstance(dataset, Dataset):
        raise ValueError("dataset: expected a Dataset")
    scenarios = _convert_to_tuple(scenarios, "scenarios")
    if not scenarios:
        raise ValueError("scenarios: expected at least one Scenario")
    if not isinstance(predictions, pd.DataFrame) or not predictions.columns.is_unique or set(predictions.columns) != set(PREDICTION_COLUMNS):
        raise ValueError(f"predictions: expected columns {PREDICTION_COLUMNS}")
    checked = predictions.copy()
    for field in ("model", "scenario", "target"):
        if any(not isinstance(value, str) or not value.strip() for value in checked[field]):
            raise ValueError(f"predictions: invalid {field}")
    for field in ("cutoff", "target_at"):
        checked[field] = [_convert_timestamp(value, field) for value in checked[field]]
    for cutoff, target_at in zip(checked["cutoff"], checked["target_at"]):
        if (cutoff.tz is None) != (target_at.tz is None) or target_at <= cutoff:
            raise ValueError("predictions: target_at must be after compatible cutoff")
    if checked.duplicated(["model", "scenario", "cutoff", "target_at", "target"]).any():
        raise ValueError("predictions: duplicate prediction")
    for field in ("prediction", "actual"):
        for value in checked[field]:
            _check_finite_number(value, field)
    functions = _resolve_metrics(metrics)
    if checked.empty:
        return pd.DataFrame(columns=METRIC_COLUMNS)
    targets = checked["target"].unique()
    if len(targets) != 1:
        raise ValueError("predictions: expected one target per evaluation")
    prepared = _prepare(dataset, targets[0], scenarios)
    return _evaluate(checked, dataset, prepared, functions)


def _evaluate(predictions: pd.DataFrame, dataset: Dataset, prepared,
              functions: Mapping[str, Metric]) -> pd.DataFrame:
    """Score predictions using prevalidated scenario requests and actuals."""
    definitions = {scenario.name: scenario for scenario, _, _ in prepared}
    expected = {(request.scenario, request.cutoff, date): actuals[date, request.target]
                for _, request, actuals in prepared for date in request.forecast_dates}
    for (model, scenario, target), group in predictions.groupby(["model", "scenario", "target"], sort=False):
        if scenario not in definitions:
            raise ValueError(f"predictions: unknown scenario {scenario!r}")
        actual_keys = set()
        for row in group.itertuples(index=False):
            key = (scenario, row.cutoff, row.target_at)
            if key not in expected:
                raise ValueError(f"predictions: unexpected date for model {model!r}, scenario {scenario!r}, cutoff {row.cutoff}")
            if row.actual != expected[key]:
                raise ValueError(f"predictions: actual mismatch for model {model!r}, scenario {scenario!r}, cutoff {row.cutoff}, date {row.target_at}")
            actual_keys.add(key)
        required = {key for key in expected if key[0] == scenario}
        if actual_keys != required:
            raise ValueError(f"predictions: incomplete model {model!r}, scenario {scenario!r}")
    return _score(predictions, functions, dataset, prepared)


def _convert_to_tuple(values: Iterable[_Item], label: str) -> tuple[_Item, ...]:
    if isinstance(values, (str, bytes, Mapping, Set)):
        raise ValueError(f"{label}: expected an ordered sequence")
    try:
        return tuple(values)
    except TypeError as exc:
        raise ValueError(f"{label}: expected an ordered sequence") from exc


def _convert_models_to_dict(models: Iterable[ForecastAdapter]) -> dict[str, ForecastAdapter]:
    adapters: dict[str, ForecastAdapter] = {}
    try:
        iterator = iter(models)
    except TypeError as exc:
        raise ValueError("models: expected iterable adapters") from exc
    for adapter in iterator:
        name = getattr(adapter, "name", None)
        if not isinstance(name, str) or not name.strip() or not callable(getattr(adapter, "predict", None)):
            raise ValueError(f"Invalid adapter {name!r}: expected a name and a predict method")
        if name in adapters:
            raise ValueError(f"Duplicate adapter name {name!r}")
        adapters[name] = adapter
    if not adapters:
        raise ValueError("models: expected at least one adapter")
    return adapters


def _convert_predictions_to_rows(
    name: str, response: object, request: ForecastRequest, actuals: _Actuals
) -> Iterator[_PredictionRow]:
    label = f"Adapter {name!r} at cutoff {request.cutoff}"
    expected_columns = {"target_at", request.target}
    if (
        not isinstance(response, pd.DataFrame)
        or not response.columns.is_unique
        or set(response.columns) != expected_columns
    ):
        raise ValueError(f"{label}: expected columns {sorted(expected_columns)!r}")

    positions: dict[pd.Timestamp, int] = {}
    expected_dates = set(request.forecast_dates)
    for position, value in enumerate(response["target_at"]):
        target_at = _convert_timestamp(value, label)
        if target_at not in expected_dates:
            raise ValueError(f"{label}: unexpected forecast date {target_at}")
        if target_at in positions:
            raise ValueError(f"{label}: duplicate forecast date {target_at}")
        positions[target_at] = position

    values = response[request.target].array
    for target_at in request.forecast_dates:
        if target_at not in positions:
            raise ValueError(f"{label}: missing forecast date {target_at}")
        position = positions[target_at]
        prediction = _check_finite_number(values[position], f"{label}, {request.target} at {target_at}")
        yield (name, request.scenario, request.cutoff, target_at, request.target,
               prediction, actuals[target_at, request.target])


def _resolve_metrics(metrics: Mapping[str, Metric] | None) -> dict[str, Metric]:
    if metrics is None:
        return {"mae": mae}
    if not isinstance(metrics, Mapping):
        raise ValueError("metrics: expected a mapping of names to callables")
    functions = dict(metrics)
    for name, function in functions.items():
        if not isinstance(name, str) or not name or not callable(function):
            raise ValueError(f"Invalid metric {name!r}: expected a name and a callable")
    return functions


def _score(predictions: pd.DataFrame, functions: Mapping[str, Metric], dataset: Dataset,
           prepared) -> pd.DataFrame:
    rows: list[_MetricRow] = []
    requests = {}
    definitions = {}
    for scenario, request, _ in prepared:
        definitions[scenario.name] = scenario
        requests.setdefault(scenario.name, []).append(request)
    for (model, scenario, target), group in predictions.groupby(["model", "scenario", "target"], sort=False):
        points = group.sort_values(["cutoff", "target_at"])[["cutoff", "target_at", "actual", "prediction"]].reset_index(drop=True)
        evaluation = Evaluation(model, target, definitions[scenario], points,
                                tuple(requests[scenario]), dataset)
        for metric, function in functions.items():
            label = f"Metric {metric!r}, model {model!r}, scenario {scenario!r}"
            try:
                value = float(_check_finite_number(function(evaluation), label))
                if not isfinite(value):
                    raise ValueError("result is not finite")
            except Exception as exc:
                raise ValueError(f"{label}: {exc}") from exc
            rows.append((model, scenario, target, metric, value, len(group)))
    return pd.DataFrame(rows, columns=METRIC_COLUMNS)
