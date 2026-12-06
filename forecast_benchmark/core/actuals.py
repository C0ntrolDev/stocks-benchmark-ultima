from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from .contracts import ForecastRequest, Scenario
from .dataset import Dataset
from .schema import Schema, schema_after_derive, schema_after_drop, schema_after_rename, schema_after_select

_ColumnValues = (Sequence, pd.Series, pd.Index, np.ndarray, pd.api.extensions.ExtensionArray)


@dataclass(frozen=True)
class TruthContext:
    """Provide on-demand reads of anchor observations to fact builders."""

    scenario: Scenario
    request: ForecastRequest
    dataset: Dataset

    @property
    def cutoff_row(self) -> pd.Series | None:
        table = self.request.anchor.partition(".")[0]
        return self.dataset.row_at(table, self.request.context_end)

    @property
    def target_rows(self) -> pd.DataFrame:
        table = self.request.anchor.partition(".")[0]
        return self.dataset.rows_at(table, self.request.forecast_dates)

    @property
    def future_rows(self) -> pd.DataFrame:
        table = self.request.anchor.partition(".")[0]
        return self.dataset.window(table, after=self.request.cutoff, through=max(self.request.forecast_dates))


class Actuals:
    """Build the typed facts to evaluate on each step's requested dates."""

    def __init__(self) -> None:
        self._schema: Schema = MappingProxyType({})

    @property
    def schema(self) -> Schema:
        return self._schema

    def column(self, ref: str, *, name: str | None = None, dtype: type = float) -> "Actuals":
        if not isinstance(ref, str) or not all(ref.partition(".")[::2]):
            raise ValueError(f"{ref!r}: expected table.column")
        name = ref if name is None else name
        return _ColumnActuals(self, ref, name, schema_after_derive(self.schema, name, dtype))

    def derive(self, name: str, dtype: type,
               fn: Callable[[pd.DataFrame, TruthContext], Any]) -> "Actuals":
        if not callable(fn):
            raise ValueError("derive: expected a callable")
        return _DerivedActuals(self, name, fn, schema_after_derive(self.schema, name, dtype))

    def rename(self, mapping: Mapping[str, str] | None = None, /, **kwargs: str) -> "Actuals":
        schema = schema_after_rename(self.schema, mapping, **kwargs)
        changes = {**(mapping if mapping is not None else {}), **kwargs}
        return _RenamedActuals(self, changes, schema)

    def select(self, *columns: str) -> "Actuals":
        return _SelectedActuals(self, columns, schema_after_select(self.schema, columns))

    def drop(self, *columns: str) -> "Actuals":
        return _DroppedActuals(self, columns, schema_after_drop(self.schema, columns, allow_empty=True))

    def _build(self, ctx: TruthContext) -> pd.DataFrame:
        return pd.DataFrame({"target_at": list(ctx.request.forecast_dates)})


@dataclass(frozen=True, eq=False)
class _ColumnActuals(Actuals):
    _inner: Actuals
    _ref: str
    _col_name: str
    _schema: Schema

    def _build(self, ctx: TruthContext) -> pd.DataFrame:
        frame = self._inner._build(ctx)
        table, _, column = self._ref.partition(".")
        try:
            rows = ctx.dataset.rows_at(table, ctx.request.forecast_dates)
        except ValueError as exc:
            raise ValueError(f"{self._ref}: {exc}") from exc
        if column not in rows:
            raise ValueError(f"{self._ref}: unknown table or column")
        frame[self._col_name] = pd.Series(list(rows[column]), dtype=object).array
        return frame


@dataclass(frozen=True, eq=False)
class _DerivedActuals(Actuals):
    _inner: Actuals
    _col_name: str
    _fn: Callable[[pd.DataFrame, TruthContext], Any]
    _schema: Schema

    def _build(self, ctx: TruthContext) -> pd.DataFrame:
        frame = self._inner._build(ctx).copy(deep=True)
        values = self._fn(frame.copy(deep=True), ctx)
        if not isinstance(values, _ColumnValues) or isinstance(values, (str, bytes, bytearray, Mapping, Set)):
            raise ValueError(f"{self._col_name}: expected a sequence of values")
        if getattr(values, "ndim", 1) != 1 or len(values) != len(frame):
            raise ValueError(f"{self._col_name}: expected one value for each of {len(frame)} rows")
        frame[self._col_name] = pd.Series(list(values), dtype=object).array
        return frame


@dataclass(frozen=True, eq=False)
class _RenamedActuals(Actuals):
    _inner: Actuals
    _mapping: dict[str, str]
    _schema: Schema

    def _build(self, ctx: TruthContext) -> pd.DataFrame:
        return self._inner._build(ctx).rename(columns=self._mapping)


@dataclass(frozen=True, eq=False)
class _SelectedActuals(Actuals):
    _inner: Actuals
    _columns: tuple[str, ...]
    _schema: Schema

    def _build(self, ctx: TruthContext) -> pd.DataFrame:
        return self._inner._build(ctx)[["target_at", *self._columns]].copy()


@dataclass(frozen=True, eq=False)
class _DroppedActuals(Actuals):
    _inner: Actuals
    _columns: tuple[str, ...]
    _schema: Schema

    def _build(self, ctx: TruthContext) -> pd.DataFrame:
        return self._inner._build(ctx).drop(columns=list(self._columns)).copy()
