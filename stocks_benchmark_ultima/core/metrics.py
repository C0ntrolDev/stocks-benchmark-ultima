from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, TypeAlias

import numpy as np
import pandas as pd

from .evaluation import Evaluation
from .schema import Schema, _check_column_name, _finite_real

Metric: TypeAlias = Callable[[Evaluation], Any]
_NUMERIC = (float, int)


class _ActualSchemaError(ValueError):
    """The metric cannot use the actuals regardless of the model."""


def _check_type(schema: Schema, column: str, types: tuple[type, ...], *, actual: bool = False) -> None:
    try:
        if any(schema.get(column) is dtype for dtype in types):
            return
    except TypeError:
        pass
    error = _ActualSchemaError if actual else ValueError
    side = "actuals" if actual else "predictions"
    expected = " or ".join(dtype.__name__ for dtype in types)
    raise error(f"{side}: expected column {column!r} of type {expected}")


def _values(frame: pd.DataFrame, column: str) -> np.ndarray:
    return frame[column].to_numpy(dtype=np.float64)


@dataclass(frozen=True)
class MAE:
    pred: str = "prediction"
    actual: str = "actual"

    def validate(self, pred_schema: Schema, actual_schema: Schema) -> None:
        _check_type(actual_schema, self.actual, _NUMERIC, actual=True)
        _check_type(pred_schema, self.pred, _NUMERIC)

    def __call__(self, evaluation: Evaluation) -> float:
        errors = _values(evaluation.predictions, self.pred) - _values(evaluation.actuals, self.actual)
        return float(np.mean(np.abs(errors)))


@dataclass(frozen=True)
class MSE:
    pred: str = "prediction"
    actual: str = "actual"

    def validate(self, pred_schema: Schema, actual_schema: Schema) -> None:
        _check_type(actual_schema, self.actual, _NUMERIC, actual=True)
        _check_type(pred_schema, self.pred, _NUMERIC)

    def __call__(self, evaluation: Evaluation) -> float:
        errors = _values(evaluation.predictions, self.pred) - _values(evaluation.actuals, self.actual)
        return float(np.mean(np.square(errors)))


@dataclass(frozen=True)
class Accuracy:
    pred: str = "direction"
    actual: str = "direction"

    def validate(self, pred_schema: Schema, actual_schema: Schema) -> None:
        if self.actual not in actual_schema:
            raise _ActualSchemaError(f"actuals: missing column {self.actual!r}")
        _check_type(pred_schema, self.pred, (actual_schema[self.actual],))

    def __call__(self, evaluation: Evaluation) -> float:
        predicted = evaluation.predictions[self.pred]
        actual = evaluation.actuals[self.actual]
        return sum(bool(left == right) for left, right in zip(predicted, actual)) / len(actual)


@dataclass(frozen=True)
class BrierScore:
    pred: str = "prob_up"
    actual: str = "is_up"

    def validate(self, pred_schema: Schema, actual_schema: Schema) -> None:
        _check_type(actual_schema, self.actual, (bool, int), actual=True)
        _check_type(pred_schema, self.pred, (float,))

    def _check_binary_actuals(self, frame: pd.DataFrame) -> None:
        values = frame[self.actual]
        binary = (False, True) if pd.api.types.is_bool_dtype(values.dtype) else (0, 1)
        if not values.isin(binary).all():
            raise ValueError(f"actuals: column {self.actual!r} must contain binary values")

    def __call__(self, evaluation: Evaluation) -> float:
        actuals = evaluation.actuals
        self._check_binary_actuals(actuals)
        errors = _values(evaluation.predictions, self.pred) - _values(actuals, self.actual)
        return float(np.mean(np.square(errors)))


@dataclass(frozen=True)
class PinballLoss:
    quantiles: Mapping[float, str]
    actual: str = "actual"

    def __post_init__(self) -> None:
        if not isinstance(self.quantiles, Mapping) or not self.quantiles:
            raise ValueError("quantiles: expected a non-empty mapping of levels to column names")
        checked = {}
        for level, column in self.quantiles.items():
            level = _quantile_level(level)
            if level in checked:
                raise ValueError(f"quantiles: duplicate level {level!r}")
            _check_column_name(column)
            checked[level] = column
        object.__setattr__(self, "quantiles", MappingProxyType(checked))

    def validate(self, pred_schema: Schema, actual_schema: Schema) -> None:
        _check_type(actual_schema, self.actual, _NUMERIC, actual=True)
        for column in self.quantiles.values():
            _check_type(pred_schema, column, _NUMERIC)

    def __call__(self, evaluation: Evaluation) -> float:
        actual = _values(evaluation.actuals, self.actual)
        predictions = evaluation.predictions
        losses = []
        for level, column in self.quantiles.items():
            errors = actual - _values(predictions, column)
            losses.append(np.maximum(level * errors, (level - 1) * errors))
        return float(np.mean(losses))


def _quantile_level(level: object) -> float:
    if _finite_real(level) and 0 < level < 1:
        value = float(level)
        if 0 < value < 1:
            return value
    raise ValueError(f"quantiles: expected a level strictly between 0 and 1, got {level!r}")
