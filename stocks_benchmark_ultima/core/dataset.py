from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from typing import TypeAlias

import numpy as np
import pandas as pd

from .schema import _is_integral


TimestampInput: TypeAlias = date | str | np.datetime64
HistoryWindow: TypeAlias = timedelta | pd.Timedelta | int


class Dataset:
    """Prepare named pandas DataFrames for a backtest.

    Pass `tables={"market": quotes}` and `time_columns={"market": "close_at"}`
    to use `close_at` for both history slices and exact forecast-date lookups.
    The anchor table supplies the existing timestamps of the backtest.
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
            sorted_frame = frame.iloc[order].copy()
            sorted_frame.columns = frame.columns.copy(deep=True)
            self._tables[name] = _Table(sorted_frame, observed.take(order), observed_column)

    def _field(self, ref: str) -> tuple["_Table", str]:
        if not isinstance(ref, str):
            raise ValueError(f"{ref!r}: expected table.column")
        name, _, column = ref.partition(".")
        if not name or not column or name not in self._tables or column not in self._tables[name].frame.columns:
            raise ValueError(f"{ref}: unknown table or column")
        return self._tables[name], column

    def slice(self, cutoff: TimestampInput, history_windows: Mapping[str, HistoryWindow]) -> "History":
        """Return named fields with a duration or row-count window ending at cutoff."""
        timestamp = _convert_timestamp(cutoff, "cutoff")
        fields = {}
        for ref, (table, column, rows) in self._history_slices(timestamp, history_windows).items():
            fields[ref] = pd.Series(table.frame[column].iloc[rows].array.copy(),
                                    index=table.observed[rows], name=ref)
        return History._from_owned_fields(fields)

    def _history_slices(
        self, cutoff: pd.Timestamp, history_windows: Mapping[str, HistoryWindow],
    ) -> dict[str, tuple["_Table", str, slice]]:
        if not isinstance(history_windows, Mapping):
            raise ValueError("history_windows: expected a mapping of full field references")
        slices = {}
        for ref, window in history_windows.items():
            table, column = self._field(ref)
            window = _check_history_window(window, f"history_windows[{ref!r}]")
            self._check_timezone(table, cutoff, ref)
            end = _right_position(table.observed, cutoff)
            if isinstance(window, int):
                start = max(0, end - window)
            else:
                try:
                    lower = cutoff - window
                except (OverflowError, ValueError) as exc:
                    raise ValueError(f"{ref}: invalid history boundary") from exc
                start = _right_position(table.observed, lower)
            slices[ref] = table, column, slice(start, end)
        return slices

    @staticmethod
    def _check_timezone(table: "_Table", timestamp: pd.Timestamp, label: str, *, allow_empty: bool = True) -> None:
        if allow_empty and table.observed.empty:
            return
        if (table.observed.tz is None) != (timestamp.tz is None):
            raise ValueError(f"{label}: incompatible time zone for {timestamp}")

    def _get_table(self, name: str) -> "_Table":
        if not isinstance(name, str) or name not in self._tables:
            raise ValueError(f"Unknown table {name!r}")
        return self._tables[name]

    def _unique_table(self, table_name: str, label: str) -> "_Table":
        table = self._get_table(table_name)
        if not table.observed.is_unique:
            repeated = table.observed[table.observed.duplicated()][0]
            raise ValueError(f"{label} at {repeated}: ambiguous timestamp")
        return table

    def _anchor_times(self, anchor: str) -> pd.DatetimeIndex:
        self._field(anchor)
        return self._unique_table(anchor.partition(".")[0], anchor).observed

    def _forecast_times(self, anchor: str, cutoff: pd.Timestamp,
                        dates: Collection[pd.Timestamp]) -> tuple[tuple[pd.Timestamp, ...], pd.Timestamp | None]:
        times = self._anchor_times(anchor)
        table, _ = self._field(anchor)
        self._check_timezone(table, cutoff, anchor)
        if times.empty:
            return (), None
        first = self._window_position(table, cutoff, anchor, "cutoff")
        last = self._window_position(table, max(dates), anchor, "target_at")
        return tuple(times[first:last]), times[first - 1] if first else None

    def table(self, name: str) -> pd.DataFrame:
        """Return a copy sorted by the table's observation time."""
        return self._get_table(name).copy_rows(slice(None))

    def row_at(self, table: str, timestamp: TimestampInput | None) -> pd.Series | None:
        """Return the unique row at an exact observation time, or None for a None timestamp."""
        if timestamp is None:
            self._unique_table(table, table)
            return None
        return self.rows_at(table, (timestamp,)).iloc[0].copy()

    def rows_at(self, table: str, dates: Collection[TimestampInput]) -> pd.DataFrame:
        """Return exact observations in the order of the requested dates."""
        data = self._unique_table(table, table)
        if not isinstance(dates, Collection) or isinstance(dates, (str, bytes)):
            raise ValueError(f"{table}: expected a collection of dates")
        positions = []
        for date in dates:
            timestamp = _convert_timestamp(date, table)
            self._check_timezone(data, timestamp, table, allow_empty=False)
            try:
                positions.append(data.observed.get_loc(timestamp))
            except KeyError as exc:
                raise ValueError(f"{table} at {timestamp}: missing actual row") from exc
        return data.copy_rows(positions)

    def window(self, table: str, *, after: TimestampInput | None = None,
               through: TimestampInput | None = None) -> pd.DataFrame:
        """Return observations in (after, through], with None for an open bound."""
        data = self._get_table(table)
        start = self._window_position(data, after, table, "after") if after is not None else None
        end = self._window_position(data, through, table, "through") if through is not None else None
        return data.copy_rows(slice(start, end))

    def _window_position(self, table: "_Table", bound: TimestampInput, name: str, side: str) -> int:
        label = f"{name} {side}"
        timestamp = _convert_timestamp(bound, label)
        self._check_timezone(table, timestamp, label, allow_empty=False)
        return _right_position(table.observed, timestamp)


def _right_position(observed: pd.DatetimeIndex, timestamp: pd.Timestamp) -> int:
    if observed.empty or timestamp < observed[0]:
        return 0
    if timestamp >= observed[-1]:
        return len(observed)
    # Floor to the index unit so the right insertion point includes every observation at the bound.
    return int(observed.searchsorted(timestamp.as_unit(observed.unit), side="right"))


class History:
    """Limited independent field histories. Reads return defensive copies."""

    def __init__(self, fields: Mapping[str, pd.Series]) -> None:
        self.__fields = {ref: _copy_series(values) for ref, values in fields.items()}

    @classmethod
    def _from_owned_fields(cls, fields: dict[str, pd.Series]) -> "History":
        history = cls.__new__(cls)
        history.__fields = fields
        return history

    @property
    def fields(self) -> frozenset[str]:
        return frozenset(self.__fields)

    def __contains__(self, ref: str) -> bool:
        return ref in self.__fields

    def series(self, ref: str) -> pd.Series:
        if ref not in self.__fields:
            raise ValueError(f"{ref}: missing history field")
        return _copy_series(self.__fields[ref])


def _copy_series(values: pd.Series) -> pd.Series:
    copied = values.copy(deep=True)
    copied.index = values.index.copy(deep=True)
    return copied


@dataclass
class _Table:
    frame: pd.DataFrame
    observed: pd.DatetimeIndex
    time_column: str

    def copy_rows(self, rows: slice | list[int]) -> pd.DataFrame:
        frame = self.frame.iloc[rows].copy()
        frame.index = self.observed[rows].copy(deep=True, name=self.time_column)
        frame.columns = self.frame.columns.copy(deep=True)
        return frame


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


def _check_history_window(value: object, label: str) -> HistoryWindow:
    if _is_integral(value) and value > 0:
        return int(value)
    if isinstance(value, (timedelta, pd.Timedelta)) and value > timedelta(0):
        return value
    raise ValueError(f"{label}: expected a positive duration or integer row count")
