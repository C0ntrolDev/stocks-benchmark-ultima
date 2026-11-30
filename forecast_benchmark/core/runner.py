from collections.abc import Hashable, Iterable, Iterator, Mapping, Set
from dataclasses import dataclass
from typing import TypeAlias, TypeVar

import pandas as pd

from .contracts import ForecastAdapter, ForecastRequest
from .dataset import (
    Dataset,
    HistoryWindow,
    TimestampInput,
    _Actuals,
    _NumericValue,
    _check_finite_number,
    _convert_timestamp,
)
from .metrics import Metric, mae


_PredictionRow: TypeAlias = tuple[str, pd.Timestamp, pd.Timestamp, str, _NumericValue, _NumericValue]
_MetricRow: TypeAlias = tuple[Hashable, Hashable, str, float, int]
_Item = TypeVar("_Item")
_Cutoff = TypeVar("_Cutoff", bound=TimestampInput)

PREDICTION_COLUMNS: list[str] = ["model", "cutoff", "target_at", "target", "prediction", "actual"]
METRIC_COLUMNS: list[str] = ["model", "target", "metric", "value", "n_scored"]


@dataclass
class Report:
    """Hold one row per prediction and one row per model, target and metric."""

    predictions: pd.DataFrame
    metrics: pd.DataFrame


def run(
    dataset: Dataset,
    models: Iterable[ForecastAdapter],
    targets: Iterable[str],
    forecasts: Mapping[_Cutoff, Iterable[TimestampInput]],
    history_window: HistoryWindow,
    history_windows: Mapping[str, HistoryWindow] | None = None,
    metrics: Mapping[str, Metric] | None = None,
) -> Report:
    """Run each model on the same history at each scheduled cutoff.

    Pass a `Dataset`, adapters with unique names, and targets such as
    `["market.close"]`. Set `forecasts={cutoff: [date1, date2]}` using exact
    dates after the cutoff, with an observed value for every target and date.
    Cutoffs run in the supplied order.

    Set a positive `history_window` and optional per-table `history_windows`.
    Pass `metrics={"mae": mae, "mse": mse}` to choose metrics. The default is
    MAE. The returned report includes individual predictions with actuals
    and aggregate metrics per model and target.
    """
    if not isinstance(dataset, Dataset):
        raise ValueError("dataset: expected a Dataset")
    targets = _convert_targets(targets)
    requests = _convert_forecasts_to_requests(forecasts, targets)
    adapters = _convert_models_to_dict(models)
    functions = _resolve_metrics(metrics)
    windows = dataset._windows(history_window, history_windows)
    bounds = [dataset._history_bounds(request.cutoff, windows) for request in requests]
    dates = dict.fromkeys(date for request in requests for date in request.forecast_dates)
    actuals = dataset._actuals(targets, dates)

    rows: list[_PredictionRow] = []
    for request, cutoff_bounds in zip(requests, bounds):
        history = dataset._slice(request.cutoff, cutoff_bounds)
        for name, adapter in adapters.items():
            response = adapter.predict(history, request)
            rows.extend(_convert_predictions_to_rows(name, response, request, actuals))
    predictions = pd.DataFrame(rows, columns=PREDICTION_COLUMNS)
    return Report(predictions, _score(predictions, functions))


def evaluate(
    predictions: pd.DataFrame, metrics: Mapping[str, Metric] | None = None
) -> pd.DataFrame:
    """Recompute metrics from `report.predictions` without running the models.

    Metric functions receive `(y_true, y_pred)` as one-dimensional arrays
    ordered by `cutoff` and `target_at` within each model and target.
    """
    return _score(predictions, _resolve_metrics(metrics))


def _convert_targets(values: Iterable[str]) -> tuple[str, ...]:
    targets = _convert_to_tuple(values, "targets")
    if not targets:
        raise ValueError("targets: expected at least one target")
    seen: set[str] = set()
    for target in targets:
        if not isinstance(target, str):
            raise ValueError(f"Invalid target {target!r}, expected table.column")
        table, _, column = target.partition(".")
        if not table or not column:
            raise ValueError(f"Invalid target {target!r}, expected table.column")
        if target in seen:
            raise ValueError(f"Duplicate target {target!r}")
        seen.add(target)
    return targets


def _convert_forecasts_to_requests(
    forecasts: Mapping[_Cutoff, Iterable[TimestampInput]], targets: tuple[str, ...]
) -> list[ForecastRequest]:
    if not isinstance(forecasts, Mapping) or not forecasts:
        raise ValueError("forecasts: expected a non-empty cutoff-to-dates mapping")
    requests: list[ForecastRequest] = []
    cutoffs: set[pd.Timestamp] = set()
    for raw_cutoff, values in forecasts.items():
        cutoff = _convert_timestamp(raw_cutoff, "cutoff")
        if requests and (requests[0].cutoff.tz is None) != (cutoff.tz is None):
            raise ValueError(f"Incompatible time zone for cutoff {cutoff}")
        if cutoff in cutoffs:
            raise ValueError(f"Duplicate cutoff {cutoff}")
        cutoffs.add(cutoff)

        label = f"forecast_dates for cutoff {cutoff}"
        raw_dates = _convert_to_tuple(values, label)
        if not raw_dates:
            raise ValueError(f"{label}: expected at least one date")
        dates: dict[pd.Timestamp, None] = {}
        for value in raw_dates:
            target_at = _convert_timestamp(value, label)
            if (target_at.tz is None) != (cutoff.tz is None):
                raise ValueError(f"{label}: incompatible time zone for {target_at}")
            if target_at <= cutoff:
                raise ValueError(f"{label}: date {target_at} must be after the cutoff")
            if target_at in dates:
                raise ValueError(f"{label}: duplicate date {target_at}")
            dates[target_at] = None
        requests.append(ForecastRequest(cutoff, tuple(dates), targets))
    return requests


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
        if not isinstance(name, str) or not name or not callable(getattr(adapter, "predict", None)):
            raise ValueError(f"Invalid adapter {name!r}: expected a name and a predict method")
        if name in adapters:
            raise ValueError(f"Duplicate adapter name {name!r}")
        adapters[name] = adapter
    return adapters


def _convert_predictions_to_rows(
    name: str, response: object, request: ForecastRequest, actuals: _Actuals
) -> Iterator[_PredictionRow]:
    label = f"Adapter {name!r} at cutoff {request.cutoff}"
    expected_columns = {"target_at", *request.targets}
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

    columns = {target: response[target].array for target in request.targets}
    for target_at in request.forecast_dates:
        if target_at not in positions:
            raise ValueError(f"{label}: missing forecast date {target_at}")
        position = positions[target_at]
        for target, values in columns.items():
            prediction = _check_finite_number(values[position], f"{label}, {target} at {target_at}")
            yield name, request.cutoff, target_at, target, prediction, actuals[target_at, target]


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


def _score(predictions: pd.DataFrame, functions: Mapping[str, Metric]) -> pd.DataFrame:
    rows: list[_MetricRow] = []
    for (model, target), group in predictions.groupby(["model", "target"], sort=False):
        ordered = group.sort_values(["cutoff", "target_at"])
        y_true = ordered["actual"].to_numpy(dtype=float)
        y_pred = ordered["prediction"].to_numpy(dtype=float)
        for metric, function in functions.items():
            rows.append((model, target, metric, float(function(y_true, y_pred)), len(group)))
    return pd.DataFrame(rows, columns=METRIC_COLUMNS)
