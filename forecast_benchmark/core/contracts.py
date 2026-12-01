from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol

import pandas as pd

from .dataset import History, HistoryWindow, TimestampInput, _check_duration, _convert_timestamp


@dataclass(frozen=True)
class Scenario:
    name: str
    cutoff: TimestampInput
    forecast_dates: Sequence[TimestampInput]
    history_windows: Mapping[str, HistoryWindow]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("scenario name: expected a non-empty string")
        cutoff = _convert_timestamp(self.cutoff, f"Scenario {self.name!r} cutoff")
        if isinstance(self.forecast_dates, (str, bytes, Mapping, set, frozenset)):
            raise ValueError("forecast_dates: expected an ordered sequence")
        try:
            dates = tuple(_convert_timestamp(value, "forecast_dates") for value in self.forecast_dates)
        except TypeError as exc:
            raise ValueError("forecast_dates: expected an ordered sequence") from exc
        if not dates or len(set(dates)) != len(dates):
            raise ValueError("forecast_dates: expected non-empty unique dates")
        for value in dates:
            if (value.tz is None) != (cutoff.tz is None):
                raise ValueError("forecast_dates: incompatible time zone")
            if value <= cutoff:
                raise ValueError(f"forecast_dates: {value} must be after cutoff {cutoff}")
        if not isinstance(self.history_windows, Mapping):
            raise ValueError("history_windows: expected a mapping")
        windows = {}
        for ref, duration in self.history_windows.items():
            if not isinstance(ref, str) or not all(ref.partition(".")[::2]):
                raise ValueError("history_windows: expected full table.column references")
            windows[ref] = _check_duration(duration, f"history_windows[{ref!r}]")
        object.__setattr__(self, "cutoff", cutoff)
        object.__setattr__(self, "forecast_dates", dates)
        object.__setattr__(self, "history_windows", MappingProxyType(windows))


@dataclass(frozen=True)
class ForecastRequest:
    scenario: str
    cutoff: pd.Timestamp
    target: str
    forecast_dates: tuple[pd.Timestamp, ...]
    future_index: tuple[pd.Timestamp, ...]
    context_end: pd.Timestamp | None


class ForecastAdapter(Protocol):
    @property
    def name(self) -> str: ...

    def predict(self, history: History, request: ForecastRequest, /) -> pd.DataFrame: ...
