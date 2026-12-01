from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from math import isfinite
from numbers import Real
from typing import TypeAlias

import numpy as np
import pandas as pd


TimestampInput: TypeAlias = date | str | np.datetime64
HistoryWindow: TypeAlias = timedelta | pd.Timedelta
_NumericValue: TypeAlias = Real | Decimal
_Actuals: TypeAlias = dict[tuple[pd.Timestamp, str], _NumericValue]


class Dataset:
    """Prepare named pandas DataFrames for a backtest.

    Pass `tables={"market": quotes}` and `time_columns={"market": "close_at"}`
    to use `close_at` for both history slices and exact forecast-date lookups.
    Each target needs one finite observed value on every requested date.
    """

    def __init__(
        self,
        tables: Mapping[str, pd.DataFrame],
        time_columns: Mapping[str, str],
    ) -> None:
        for label, mapping in (("tables", tables), ("time_columns", time_columns)):
            if not isinstance(mapping, Mapping):
                raise ValueError(f"{label}: expected a mapping")
        for name in time_columns.keys() - tables.keys():
            raise ValueError(f"Unknown table {name!r}")

        self._tables: dict[str, _Table] = {}
        for name, frame in tables.items():
            if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
                raise ValueError(f"{name}: expected a DataFrame with unique columns")
            observed_column = time_columns.get(name)
            if not isinstance(observed_column, str) or observed_column not in frame.columns:
                raise ValueError(f"{name}.{observed_column}: missing time column")

            observed = _convert_time_column(frame[observed_column], f"{name}.{observed_column}")
            order = observed.argsort(kind="stable")
            self._tables[name] = _Table(frame.iloc[order].copy(), observed.take(order))

    def _field(self, ref: str) -> tuple["_Table", str]:
        if not isinstance(ref, str):
            raise ValueError(f"{ref!r}: expected table.column")
        name, _, column = ref.partition(".")
        if name not in self._tables or column not in self._tables[name].frame.columns:
            raise ValueError(f"{ref}: unknown table or column")
        return self._tables[name], column

    def slice(self, cutoff: TimestampInput, history_windows: Mapping[str, HistoryWindow]) -> "History":
        """Return only named fields, each with its own observed-time window."""
        timestamp = _convert_timestamp(cutoff, "cutoff")
        if not isinstance(history_windows, Mapping):
            raise ValueError("history_windows: expected a mapping of full field references")
        bounds = self._history_bounds(timestamp, history_windows)
        fields = {}
        for ref, lower in bounds.items():
            table, column = self._field(ref)
            if table.observed.empty:
                observed = table.observed
                values = table.frame[column].array.copy()
            else:
                mask = (table.observed > lower) & (table.observed <= timestamp)
                observed = table.observed[mask]
                values = table.frame.loc[mask, column].array.copy()
            fields[ref] = pd.Series(values, index=observed, name=ref)
        return History(fields)

    def _history_bounds(self, cutoff: pd.Timestamp, history_windows: Mapping[str, HistoryWindow]):
        bounds = {}
        for ref, duration in history_windows.items():
            table, _ = self._field(ref)
            duration = _check_duration(duration, f"history_windows[{ref!r}]")
            self._check_timezone(table, cutoff, ref)
            try:
                bounds[ref] = cutoff - duration
            except (OverflowError, ValueError) as exc:
                raise ValueError(f"{ref}: invalid history boundary") from exc
        return bounds

    @staticmethod
    def _check_timezone(table: "_Table", timestamp: pd.Timestamp, label: str) -> None:
        if len(table.observed) and (table.observed.tz is None) != (timestamp.tz is None):
            raise ValueError(f"{label}: incompatible time zone for {timestamp}")

    def _target_times(self, target: str) -> pd.DatetimeIndex:
        table, _ = self._field(target)
        if not table.observed.is_unique:
            repeated = table.observed[table.observed.duplicated()][0]
            raise ValueError(f"{target} at {repeated}: ambiguous target timestamp")
        return table.observed

    def _forecast_times(self, target: str, cutoff: pd.Timestamp,
                        dates: Collection[pd.Timestamp]):
        times = self._target_times(target)
        table, _ = self._field(target)
        self._check_timezone(table, cutoff, target)
        future = times[(times > cutoff) & (times <= max(dates))]
        past = times[times <= cutoff]
        return tuple(future), past[-1] if len(past) else None

    def _actuals(self, target: str, dates: Collection[pd.Timestamp]) -> _Actuals:
        table, column = self._field(target)
        relevant = table.observed.isin(dates)
        observed = table.observed[relevant]
        rows = table.frame.loc[relevant].set_axis(observed)
        actuals: _Actuals = {}
        for target_at in dates:
            if target_at not in observed:
                raise ValueError(f"{target} at {target_at}: missing actual")
            actuals[target_at, target] = _check_finite_number(
                rows.at[target_at, column], f"{target} at {target_at}")
        return actuals


class History:
    """Limited independent field histories. Reads return defensive copies."""

    def __init__(self, fields: Mapping[str, pd.Series]) -> None:
        self.__fields = {ref: values.copy(deep=True) for ref, values in fields.items()}

    def series(self, ref: str) -> pd.Series:
        if ref not in self.__fields:
            raise ValueError(f"{ref}: missing history field")
        return self.__fields[ref].copy(deep=True)


@dataclass
class _Table:
    frame: pd.DataFrame
    observed: pd.DatetimeIndex


def _convert_time_column(values: pd.Series, label: str) -> pd.DatetimeIndex:
    if pd.api.types.is_datetime64_any_dtype(values.dtype):
        index = pd.DatetimeIndex(values)
        if index.hasnans:
            raise ValueError(f"{label}: missing timestamp")
        return index

    timestamps = [_convert_timestamp(value, label) for value in values]
    awareness = {timestamp.tz is not None for timestamp in timestamps}
    if len(awareness) > 1:
        raise ValueError(f"{label}: incompatible time zones")
    if awareness == {True}:
        timestamps = [timestamp.tz_convert("UTC") for timestamp in timestamps]
    return pd.DatetimeIndex(timestamps)


def _convert_timestamp(value: object, label: str) -> pd.Timestamp:
    if not isinstance(value, (date, str, np.datetime64)):
        raise ValueError(f"{label}: expected a timestamp, got {value!r}")
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label}: invalid timestamp {value!r}") from exc
    if pd.isna(timestamp):
        raise ValueError(f"{label}: missing timestamp")
    return timestamp


def _check_duration(value: object, label: str) -> HistoryWindow:
    if isinstance(value, (timedelta, pd.Timedelta)) and value > timedelta(0):
        return value
    raise ValueError(f"{label}: expected a positive duration")


def _check_finite_number(value: object, label: str) -> _NumericValue:
    if isinstance(value, (Real, Decimal)) and not isinstance(value, bool):
        try:
            if isfinite(value):
                return value
        except (OverflowError, ValueError):
            pass
    raise ValueError(f"{label}: expected a finite number, got {value!r}")
