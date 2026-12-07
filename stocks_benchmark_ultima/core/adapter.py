from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence, Set
from typing import Any

import numpy as np
import pandas as pd

from .contracts import ForecastAdapter, ForecastRequest
from .dataset import History
from .schema import (
    Schema, _freeze_schema, schema_after_derive, schema_after_drop,
    schema_after_rename, schema_after_select,
)

_ColumnValues = (Sequence, pd.Series, pd.Index, np.ndarray, pd.api.extensions.ExtensionArray)


class Adapter(ABC):
    """Base class for typed forecasts with immutable output transformations."""

    name: str

    def __init__(self, name: str, output_schema: Schema) -> None:
        _check_name(name)
        self.name = name
        self._output_schema = _freeze_schema(output_schema)

    @property
    def output_schema(self) -> Schema:
        return self._output_schema

    @abstractmethod
    def predict(self, history: History, request: ForecastRequest, /) -> pd.DataFrame:
        """Return one row per requested date with target_at and declared columns."""

    def named(self, name: str) -> "Adapter":
        return _NamedAdapter(self, name)

    def rename(self, mapping: Mapping[str, str] | None = None, /, **kwargs: str) -> "Adapter":
        schema = schema_after_rename(self.output_schema, mapping, **kwargs)
        changes = {**(mapping if mapping is not None else {}), **kwargs}
        return _RenamedAdapter(self, changes, schema)

    def select(self, *columns: str) -> "Adapter":
        return _SelectedAdapter(self, columns, schema_after_select(self.output_schema, columns))

    def drop(self, *columns: str) -> "Adapter":
        return _DroppedAdapter(self, columns, schema_after_drop(self.output_schema, columns))

    def derive(self, name: str, dtype: type,
               fn: Callable[[pd.DataFrame, History, ForecastRequest], Any]) -> "Adapter":
        if not callable(fn):
            raise ValueError("derive: expected a callable")
        return _DerivedAdapter(self, name, fn, schema_after_derive(self.output_schema, name, dtype))


class _WrappedAdapter(Adapter):
    def __init__(self, inner: ForecastAdapter) -> None:
        super().__init__(getattr(inner, "name", None), getattr(inner, "output_schema", None))
        self._inner = inner

    def predict(self, history: History, request: ForecastRequest) -> pd.DataFrame:
        return self._inner.predict(history, request)


class _NamedAdapter(Adapter):
    def __init__(self, inner: Adapter, name: str) -> None:
        _check_name(name)
        self._inner = inner
        self.name = name
        self._output_schema = inner.output_schema

    def predict(self, history: History, request: ForecastRequest) -> pd.DataFrame:
        return self._inner.predict(history, request)


class _RenamedAdapter(Adapter):
    def __init__(self, inner: Adapter, mapping: dict[str, str], schema: Schema) -> None:
        self._inner = inner
        self._mapping = mapping
        self.name = inner.name
        self._output_schema = schema

    def predict(self, history: History, request: ForecastRequest) -> pd.DataFrame:
        frame = self._inner.predict(history, request)
        _require_output_columns(frame, ["target_at", *self._inner.output_schema])
        return frame.rename(columns=self._mapping)


class _SelectedAdapter(Adapter):
    def __init__(self, inner: Adapter, columns: tuple[str, ...], schema: Schema) -> None:
        self._inner = inner
        self._columns = columns
        self.name = inner.name
        self._output_schema = schema

    def predict(self, history: History, request: ForecastRequest) -> pd.DataFrame:
        frame = self._inner.predict(history, request)
        columns = ["target_at", *self._columns]
        _require_output_columns(frame, columns)
        return frame[columns].copy()


class _DroppedAdapter(Adapter):
    def __init__(self, inner: Adapter, columns: tuple[str, ...], schema: Schema) -> None:
        self._inner = inner
        self._columns = columns
        self.name = inner.name
        self._output_schema = schema

    def predict(self, history: History, request: ForecastRequest) -> pd.DataFrame:
        frame = self._inner.predict(history, request)
        _require_output_columns(frame, ["target_at", *self._inner.output_schema])
        return frame.drop(columns=list(self._columns)).copy()


class _DerivedAdapter(Adapter):
    def __init__(self, inner: Adapter, name: str,
                 fn: Callable[[pd.DataFrame, History, ForecastRequest], Any], schema: Schema) -> None:
        self._inner = inner
        self._col = name
        self._fn = fn
        self.name = inner.name
        self._output_schema = schema

    def predict(self, history: History, request: ForecastRequest) -> pd.DataFrame:
        frame = self._inner.predict(history, request)
        _require_output_columns(frame, ["target_at", *self._inner.output_schema])
        frame = frame.copy(deep=True)
        values = self._fn(frame.copy(deep=True), history, request)
        if not isinstance(values, _ColumnValues) or isinstance(values, (str, bytes, bytearray, Mapping, Set)):
            raise ValueError(f"{self._col}: expected a sequence of values")
        if getattr(values, "ndim", 1) != 1 or len(values) != len(frame):
            raise ValueError(f"{self._col}: expected one value for each of {len(frame)} rows")
        frame[self._col] = pd.Series(list(values), dtype=object).array
        return frame


def wrap(adapter: ForecastAdapter) -> Adapter:
    """Expose fluent transformations on a third-party ForecastAdapter."""
    if isinstance(adapter, Adapter):
        return adapter
    if not callable(getattr(adapter, "predict", None)):
        raise ValueError("Invalid adapter: expected a predict method")
    return _WrappedAdapter(adapter)


def _check_name(name: object) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Invalid adapter name {name!r}: expected a non-empty string")


def _require_output_columns(response: object, columns: list[str]) -> None:
    if (not isinstance(response, pd.DataFrame) or not response.columns.is_unique
            or not set(columns).issubset(response.columns)):
        raise ValueError(f"Expected columns {columns!r}")
