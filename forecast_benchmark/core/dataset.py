from collections.abc import Collection, Iterable, Mapping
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

    def slice(
        self,
        cutoff: TimestampInput,
        history_window: HistoryWindow,
        history_windows: Mapping[str, HistoryWindow] | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Return copies of rows in each table's `(cutoff - window, cutoff]`.

        Use a positive `timedelta` or `pd.Timedelta` for `history_window`.
        Override individual table windows with `history_windows`.
        """
        timestamp = _convert_timestamp(cutoff, "cutoff")
        windows = self._windows(history_window, history_windows)
        return self._slice(timestamp, self._history_bounds(timestamp, windows))

    def _windows(
        self,
        history_window: HistoryWindow,
        history_windows: Mapping[str, HistoryWindow] | None,
    ) -> dict[str, HistoryWindow]:
        default = _check_duration(history_window, "history_window")
        windows = dict.fromkeys(self._tables, default)
        if history_windows is not None:
            if not isinstance(history_windows, Mapping):
                raise ValueError("history_windows: expected a mapping")
            for name, value in history_windows.items():
                if name not in windows:
                    raise ValueError(f"history_windows: unknown table {name!r}")
                windows[name] = _check_duration(value, f"history_windows[{name!r}]")
        return windows

    def _history_bounds(
        self, cutoff: pd.Timestamp, windows: Mapping[str, HistoryWindow]
    ) -> dict[str, pd.Timestamp]:
        bounds: dict[str, pd.Timestamp] = {}
        for name, table in self._tables.items():
            if len(table.frame) and (cutoff.tz is None) != (table.observed.tz is None):
                raise ValueError(f"{name}: incompatible time zone for cutoff {cutoff}")
            try:
                bounds[name] = cutoff - windows[name]
            except (OverflowError, ValueError) as exc:
                raise ValueError(f"{name}: invalid history boundary for cutoff {cutoff}") from exc
        return bounds

    def _slice(
        self, cutoff: pd.Timestamp, bounds: Mapping[str, pd.Timestamp]
    ) -> dict[str, pd.DataFrame]:
        history: dict[str, pd.DataFrame] = {}
        for name, table in self._tables.items():
            frame = table.frame
            if len(frame):
                observed = table.observed
                in_window = (observed > bounds[name]) & (observed <= cutoff)
                frame = frame.loc[in_window]
            history[name] = frame.copy()
        return history

    def _actuals(self, targets: Iterable[str], dates: Collection[pd.Timestamp]) -> _Actuals:
        actuals: _Actuals = {}
        targets_by_table: dict[str, dict[str, str]] = {}
        for target in targets:
            name, _, column = target.partition(".")
            if name not in self._tables or column not in self._tables[name].frame.columns:
                raise ValueError(f"{target}: unknown target table or column")
            targets_by_table.setdefault(name, {})[target] = column

        for name, columns in targets_by_table.items():
            table = self._tables[name]
            label = ", ".join(columns)

            relevant = table.observed.isin(dates)
            observed = table.observed[relevant]
            repeated = observed[observed.duplicated()]
            if len(repeated):
                raise ValueError(f"{label} at {repeated[0]}: ambiguous actual")
            rows = table.frame.loc[relevant].set_axis(observed)
            for target_at in dates:
                if target_at not in observed:
                    raise ValueError(f"{label} at {target_at}: missing actual")
                for target, column in columns.items():
                    actuals[target_at, target] = _check_finite_number(
                        rows.at[target_at, column], f"{target} at {target_at}"
                    )
        return actuals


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
