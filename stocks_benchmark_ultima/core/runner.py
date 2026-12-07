from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from numbers import Real
from types import MappingProxyType

import numpy as np
import pandas as pd

from .actuals import Actuals, TruthContext
from .contracts import ForecastAdapter, ForecastRequest, ForecastStep, Rolling, Scenario
from .dataset import Dataset, _convert_timestamp
from .evaluation import Evaluation
from .metrics import BrierScore, MAE, Metric, _ActualSchemaError
from .schema import (
    Schema, _check_column_name, _check_value, _finite_real, _freeze_schema, _is_integral, _is_missing,
)


_POINTS = ["cutoff", "target_at"]
_ACTUAL_KEYS = ["scenario", *_POINTS]
_PREDICTION_KEYS = ["model", *_ACTUAL_KEYS]
_METRIC_KEYS = ["model", "scenario", "anchor", "metric"]
_METRIC_COLUMNS = [*_METRIC_KEYS, "value", "n_scored"]


@dataclass
class Report:
    predictions: pd.DataFrame
    actuals: pd.DataFrame
    metrics: pd.DataFrame
    schemas: Mapping[str, Schema]
    actuals_schema: Schema


def run(
    dataset: Dataset,
    models: Iterable[ForecastAdapter],
    anchor: str,
    scenarios: Iterable[Scenario] = (),
    *,
    actuals: Actuals | None = None,
    metrics: Mapping[str, Metric] | None = None,
    strict_metrics: bool = True,
) -> Report:
    """Compare models on one anchor timeline and score their typed outputs."""
    _check_anchor(dataset, anchor)
    adapters, schemas = _resolve_models(models)
    definitions = _resolve_scenarios(scenarios)
    builder = _resolve_actuals(actuals, anchor)
    functions = _resolve_metrics(metrics, strict_metrics)
    prepared = _prepare(dataset, anchor, definitions)
    facts = _build_actuals(dataset, prepared, builder)
    compatible = _compatible_metrics(schemas, builder.schema, facts, functions, strict_metrics)

    frames = []
    for scenario, request in prepared:
        history = dataset.slice(request.cutoff, scenario.history_windows)
        for name, adapter in adapters.items():
            label = f"Adapter {name!r}, scenario {request.scenario!r}, cutoff {request.cutoff}"
            try:
                response = adapter.predict(history, request)
                positions = _check_output(response, request, schemas[name])
                points = response.iloc[[positions[date] for date in request.forecast_dates]].assign(
                    target_at=list(request.forecast_dates))
            except ValueError as exc:
                raise ValueError(f"{label}: {exc}") from exc
            frames.append(points.assign(model=name, scenario=scenario.name, cutoff=request.cutoff))

    outputs = list(dict.fromkeys(column for schema in schemas.values() for column in schema))
    predictions = _concat_typed(frames, _PREDICTION_KEYS, outputs)
    scores = _score(predictions, facts, schemas, builder.schema, compatible, dataset, prepared)
    return Report(predictions, facts, scores, MappingProxyType(schemas), builder.schema)


def evaluate(
    predictions: pd.DataFrame,
    *,
    dataset: Dataset,
    anchor: str,
    scenarios: Iterable[Scenario],
    actuals: Actuals | None = None,
    metrics: Mapping[str, Metric] | None = None,
    schemas: Mapping[str, Schema] | None = None,
    strict_metrics: bool = True,
) -> pd.DataFrame:
    """Recompute metrics using the supplied predictions and freshly built facts."""
    _check_anchor(dataset, anchor)
    definitions = _resolve_scenarios(scenarios)
    builder = _resolve_actuals(actuals, anchor)
    functions = _resolve_metrics(metrics, strict_metrics)
    prepared = _prepare(dataset, anchor, definitions)
    facts = _build_actuals(dataset, prepared, builder)
    checked, resolved = _check_predictions(predictions, schemas, prepared)
    if checked.empty:
        return pd.DataFrame(columns=_METRIC_COLUMNS)
    compatible = _compatible_metrics(resolved, builder.schema, facts, functions, strict_metrics)
    return _score(checked, facts, resolved, builder.schema, compatible, dataset, prepared)


def _check_anchor(dataset: Dataset, anchor: str) -> None:
    if not isinstance(dataset, Dataset):
        raise ValueError("dataset: expected a Dataset")
    if not isinstance(anchor, str) or not all(anchor.partition(".")[::2]):
        raise ValueError("anchor: expected table.column")
    dataset._field(anchor)


def _resolve_models(models: Iterable[ForecastAdapter]) -> tuple[dict[str, ForecastAdapter], dict[str, Schema]]:
    try:
        iterator = iter(models)
    except TypeError as exc:
        raise ValueError("models: expected iterable adapters") from exc
    adapters = {}
    schemas = {}
    for adapter in iterator:
        name = getattr(adapter, "name", None)
        if not isinstance(name, str) or not name.strip() or not callable(getattr(adapter, "predict", None)):
            raise ValueError(f"Invalid adapter {name!r}: expected a name and a predict method")
        if name in adapters:
            raise ValueError(f"Duplicate adapter name {name!r}")
        adapters[name] = adapter
        try:
            schemas[name] = _freeze_schema(getattr(adapter, "output_schema", None))
        except ValueError as exc:
            raise ValueError(f"Adapter {name!r}, output_schema: {exc}") from exc
    if not adapters:
        raise ValueError("models: expected at least one adapter")
    return adapters, schemas


def _resolve_scenarios(scenarios: Iterable[Scenario]) -> tuple[Scenario, ...]:
    if isinstance(scenarios, (str, bytes, Mapping, Set)):
        raise ValueError("scenarios: expected an ordered iterable of Scenario objects")
    try:
        scenarios = tuple(scenarios)
    except TypeError as exc:
        raise ValueError("scenarios: expected an iterable of Scenario objects") from exc
    if not scenarios or any(not isinstance(scenario, Scenario) for scenario in scenarios):
        raise ValueError("scenarios: expected at least one Scenario")
    if len({scenario.name for scenario in scenarios}) != len(scenarios):
        raise ValueError("scenarios: duplicate scenario name")
    return scenarios


def _resolve_actuals(actuals: Actuals | None, anchor: str) -> Actuals:
    if actuals is None:
        return Actuals().column(anchor, name="actual")
    if not isinstance(actuals, Actuals) or not actuals.schema:
        raise ValueError("actuals: expected an Actuals with at least one column")
    return actuals


def _resolve_metrics(metrics: Mapping[str, Metric] | None, strict: bool) -> dict[str, Metric]:
    if not isinstance(strict, bool):
        raise ValueError("strict_metrics: expected a bool")
    if metrics is None:
        return {"mae": MAE()}
    if not isinstance(metrics, Mapping):
        raise ValueError("metrics: expected a mapping of names to callables")
    for name, metric in metrics.items():
        if not isinstance(name, str) or not name.strip() or not callable(metric):
            raise ValueError(f"Invalid metric {name!r}: expected a name and a callable")
        if hasattr(metric, "validate") and not callable(metric.validate):
            raise ValueError(f"Metric {name!r}: validate must be callable")
    return dict(metrics)


def _prepare(dataset: Dataset, anchor: str, scenarios: tuple[Scenario, ...]) -> list[tuple[Scenario, ForecastRequest]]:
    prepared = []
    times = dataset._anchor_times(anchor)
    table, _ = dataset._field(anchor)
    for scenario in scenarios:
        for step in _resolve_steps(dataset, anchor, times, scenario):
            label = f"Scenario {scenario.name!r}, cutoff {step.cutoff}"
            try:
                dataset._check_timezone(table, step.cutoff, anchor)
                dataset._history_slices(step.cutoff, scenario.history_windows)
                dates = tuple(step.forecast_dates)
                future, context_end = dataset._forecast_times(anchor, step.cutoff, dates)
                absent = set(dates).difference(future)
                if absent:
                    raise ValueError(f"{anchor}: missing forecast dates {absent!r}")
                request = ForecastRequest(scenario.name, step.cutoff, anchor, dates, future, context_end)
                prepared.append((scenario, request))
            except ValueError as exc:
                raise ValueError(f"{label}: {exc}") from exc
    return prepared


def _resolve_steps(dataset: Dataset, anchor: str, times: pd.DatetimeIndex,
                   scenario: Scenario) -> tuple[ForecastStep, ...]:
    schedule = scenario.steps
    if not isinstance(schedule, Rolling):
        return tuple(schedule)
    table, _ = dataset._field(anchor)
    cutoffs = schedule.cutoffs
    if cutoffs is None:
        dataset._check_timezone(table, schedule.start_date, anchor)
        dataset._check_timezone(table, schedule.end_date, anchor)
        cutoffs = tuple(times[(times >= schedule.start_date) & (times <= schedule.end_date)]) if len(times) else ()
    if not cutoffs:
        raise ValueError(f"Scenario {scenario.name!r}: rolling has no cutoffs")
    steps = []
    for cutoff in cutoffs:
        dataset._check_timezone(table, cutoff, anchor)
        first = dataset._window_position(table, cutoff, anchor, "cutoff")
        remaining = len(times) - first
        if remaining < schedule.steps_ahead:
            raise ValueError(f"Scenario {scenario.name!r}, cutoff {cutoff}: "
                             f"need {schedule.steps_ahead} future anchor rows, found {remaining}")
        dates = tuple(times[first:first + schedule.steps_ahead])
        steps.append(ForecastStep(cutoff, dates[-1:] if schedule.target_dates == "last" else dates))
    return tuple(steps)


def _build_actuals(dataset: Dataset, prepared: list[tuple[Scenario, ForecastRequest]],
                   actuals: Actuals) -> pd.DataFrame:
    frames = []
    for scenario, request in prepared:
        try:
            frame = actuals._build(TruthContext(scenario, request, dataset))
            _check_values(frame, actuals.schema)
        except Exception as exc:
            raise ValueError(f"Actuals, scenario {scenario.name!r}, cutoff {request.cutoff}: {exc}") from exc
        frames.append(frame.assign(scenario=scenario.name, cutoff=request.cutoff))
    return _concat_typed(frames, _ACTUAL_KEYS, list(actuals.schema))


def _check_output(response: object, request: ForecastRequest, schema: Schema) -> dict[pd.Timestamp, int]:
    columns = ["target_at", *schema]
    if (not isinstance(response, pd.DataFrame) or not response.columns.is_unique
            or set(response.columns) != set(columns)):
        raise ValueError(f"Expected columns {columns!r}")
    dates = set(request.forecast_dates)
    positions = {}
    for position, value in enumerate(response["target_at"]):
        target_at = _convert_timestamp(value, "target_at")
        if target_at not in dates:
            raise ValueError(f"Unexpected forecast date {target_at}")
        if target_at in positions:
            raise ValueError(f"Duplicate forecast date {target_at}")
        positions[target_at] = position
    if positions.keys() != dates:
        raise ValueError(f"Missing forecast dates {dates - positions.keys()!r}")
    _check_values(response, schema)
    return positions


def _check_values(frame: pd.DataFrame, schema: Schema) -> None:
    for name, dtype in schema.items():
        for target_at, value in zip(frame["target_at"], frame[name].array):
            _check_value(value, dtype, f"{name} at {target_at}")


def _concat_typed(frames: list[pd.DataFrame], keys: list[str], columns: list[str]) -> pd.DataFrame:
    """Combine step frames without coercing types to accommodate union columns."""
    combined = pd.concat([frame[keys] for frame in frames], ignore_index=True)
    for name in columns:
        values = [frame[name] if name in frame else None for frame in frames]
        first = next(series for series in values if series is not None)
        if all(series is not None and series.dtype == first.dtype for series in values):
            combined[name] = pd.concat(values, ignore_index=True)
        else:
            combined[name] = pd.Series(
                [value for frame, series in zip(frames, values)
                 for value in (series.array if series is not None else [pd.NA] * len(frame))],
                dtype=object,
            )
    return combined


def _compatible_metrics(
    schemas: Mapping[str, Schema], actual_schema: Schema, facts: pd.DataFrame,
    functions: Mapping[str, Metric], strict: bool,
) -> dict[str, dict[str, Metric]]:
    compatible: dict[str, dict[str, Metric]] = {model: {} for model in schemas}
    for name, metric in functions.items():
        validate = getattr(metric, "validate", None)
        accepted = False
        rejected = []
        for model, schema in schemas.items():
            try:
                if validate is not None:
                    validate(schema, actual_schema)
            except _ActualSchemaError as exc:
                raise ValueError(f"Metric {name!r}, model {model!r}: {exc}") from exc
            except Exception as exc:
                if strict:
                    raise ValueError(f"Metric {name!r}, model {model!r}: {exc}") from exc
                rejected.append(f"{model!r}: {exc}")
                continue
            compatible[model][name] = metric
            accepted = True
        if not accepted:
            raise ValueError(f"Metric {name!r} is incompatible with every model ({'; '.join(rejected)})")
        if isinstance(metric, BrierScore):
            try:
                metric._check_binary_actuals(facts)
            except ValueError as exc:
                raise ValueError(f"Metric {name!r}: {exc}") from exc
    return compatible


def _check_predictions(predictions: pd.DataFrame, schemas: Mapping[str, Schema] | None,
                       prepared: list[tuple[Scenario, ForecastRequest]]) -> tuple[pd.DataFrame, dict[str, Schema]]:
    if (not isinstance(predictions, pd.DataFrame) or not predictions.columns.is_unique
            or not set(_PREDICTION_KEYS).issubset(predictions.columns)):
        raise ValueError(f"predictions: expected unique columns including {_PREDICTION_KEYS!r}")
    outputs = [column for column in predictions if column not in _PREDICTION_KEYS]
    for column in outputs:
        _check_column_name(column)
    if not outputs:
        raise ValueError("predictions: expected at least one output column")
    supplied = {}
    if schemas is not None:
        if not isinstance(schemas, Mapping):
            raise ValueError("schemas: expected a mapping of model names to schemas")
        for model, schema in schemas.items():
            if not isinstance(model, str) or not model.strip():
                raise ValueError(f"schemas: invalid model name {model!r}")
            supplied[model] = _freeze_schema(schema)

    checked = predictions.copy()
    for field in ("model", "scenario"):
        if any(not isinstance(value, str) or not value.strip() for value in checked[field]):
            raise ValueError(f"predictions: invalid {field}")
    for field in _POINTS:
        checked[field] = [_convert_timestamp(value, field) for value in checked[field]]
    if checked.duplicated(_PREDICTION_KEYS).any():
        raise ValueError("predictions: duplicate prediction")

    resolved = {}
    for model, group in checked.groupby("model", sort=False, observed=True):
        if schemas is None:
            resolved[model] = _infer_schema(group, outputs)
        else:
            if model not in supplied:
                raise ValueError(f"schemas: missing schema for model {model!r}")
            resolved[model] = supplied[model]
        schema = resolved[model]
        missing = schema.keys() - set(outputs)
        if missing:
            raise ValueError(f"predictions: model {model!r} is missing columns {missing!r}")
        for column in set(outputs) - schema.keys():
            if any(not _is_missing(value) for value in group[column]):
                raise ValueError(f"predictions: model {model!r} has undeclared column {column!r}")
        try:
            _check_values(group, schema)
        except ValueError as exc:
            raise ValueError(f"predictions: model {model!r}: {exc}") from exc

    expected: dict[str, set[tuple[pd.Timestamp, pd.Timestamp]]] = {}
    for _, request in prepared:
        expected.setdefault(request.scenario, set()).update(
            (request.cutoff, date) for date in request.forecast_dates)
    for (model, scenario), group in checked.groupby(["model", "scenario"], sort=False, observed=True):
        dates = set(zip(group["cutoff"], group["target_at"]))
        if scenario not in expected or dates != expected[scenario]:
            raise ValueError(f"predictions: unexpected or incomplete dates for model {model!r}, scenario {scenario!r}")
    return checked, resolved


def _infer_schema(frame: pd.DataFrame, outputs: list[str]) -> Schema:
    inferred = {}
    for name in outputs:
        types = {_inference_type(value) for value in frame[name].array if not _is_missing(value)}
        if len(types) == 1:
            inferred[name] = next(iter(types))
        elif types == {float, int}:
            inferred[name] = float
        elif types:
            inferred[name] = object
    return _freeze_schema(inferred)


def _inference_type(value: object) -> type:
    if isinstance(value, Enum):
        return type(value)
    if isinstance(value, (bool, np.bool_)):
        return bool
    if _is_integral(value):
        return int
    if isinstance(value, (Real, Decimal)) and not isinstance(value, np.timedelta64):
        return float
    return type(value)


def _score(
    predictions: pd.DataFrame, actuals: pd.DataFrame, schemas: Mapping[str, Schema],
    actuals_schema: Schema, compatible: Mapping[str, Mapping[str, Metric]],
    dataset: Dataset, prepared: list[tuple[Scenario, ForecastRequest]],
) -> pd.DataFrame:
    rows = []
    values = []
    definitions = {}
    requests: dict[str, list[ForecastRequest]] = {}
    for scenario, request in prepared:
        definitions[scenario.name] = scenario
        requests.setdefault(scenario.name, []).append(request)
    facts = {
        scenario: frame.sort_values(_POINTS)[[*_POINTS, *actuals_schema]].reset_index(drop=True)
        for scenario, frame in actuals.groupby("scenario", sort=False)
    }
    for (model, scenario), group in predictions.groupby(["model", "scenario"], sort=False, observed=True):
        schema = schemas[model]
        points = group.sort_values(_POINTS)[[*_POINTS, *schema]].reset_index(drop=True)
        anchor = requests[scenario][0].anchor
        evaluation = Evaluation(model, anchor, definitions[scenario], schema, actuals_schema,
                                dataset, points, facts[scenario], tuple(requests[scenario]))
        for metric, function in compatible[model].items():
            try:
                value = function(evaluation)
                if value is None:
                    raise ValueError("metric returned None")
                if isinstance(value, (Real, Decimal)) and not isinstance(value, bool):
                    finite = np.isfinite(value) if isinstance(value, np.timedelta64) else _finite_real(value)
                    if not finite:
                        raise ValueError(f"expected a finite number, got {value!r}")
            except Exception as exc:
                raise ValueError(f"Metric {metric!r}, model {model!r}, scenario {scenario!r}: {exc}") from exc
            rows.append((model, scenario, anchor, metric, len(points)))
            values.append(value)
    scores = pd.DataFrame(rows, columns=[*_METRIC_KEYS, "n_scored"])
    # Build one object per cell without letting pandas or NumPy infer the result types.
    objects = np.fromiter(values, dtype=object, count=len(values))
    scores.insert(len(_METRIC_KEYS), "value", pd.Series(objects, dtype=object, copy=False))
    return scores
