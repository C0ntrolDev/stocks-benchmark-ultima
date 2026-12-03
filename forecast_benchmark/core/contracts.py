from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral
from types import MappingProxyType
from typing import Protocol

import pandas as pd

from .dataset import History, HistoryWindow, TimestampInput, _check_duration, _convert_timestamp


@dataclass(frozen=True)
class ForecastStep:
    cutoff: TimestampInput
    forecast_dates: Sequence[TimestampInput]

    def __post_init__(self) -> None:
        cutoff = _convert_timestamp(self.cutoff, "ForecastStep cutoff")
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
        object.__setattr__(self, "cutoff", cutoff)
        object.__setattr__(self, "forecast_dates", dates)


@dataclass(frozen=True)
class Rolling:
    horizon: int
    cutoffs: tuple[pd.Timestamp, ...] | None = None
    start_date: pd.Timestamp | None = None
    end_date: pd.Timestamp | None = None


def rolling(*, horizon: int, cutoffs: Sequence[TimestampInput] | None = None,
            start_date: TimestampInput | None = None,
            end_date: TimestampInput | None = None) -> Rolling:
    """Describe forecasts after explicit cutoffs or every target row in a period."""
    if isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon <= 0:
        raise ValueError("horizon: expected a positive integer")
    if cutoffs is not None:
        if start_date is not None or end_date is not None:
            raise ValueError("rolling: choose cutoffs or start_date/end_date")
        if isinstance(cutoffs, (str, bytes, Mapping, set, frozenset)):
            raise ValueError("cutoffs: expected an ordered sequence")
        try:
            dates = tuple(_convert_timestamp(value, "cutoffs") for value in cutoffs)
        except TypeError as exc:
            raise ValueError("cutoffs: expected an ordered sequence") from exc
        if not dates or len(set(dates)) != len(dates):
            raise ValueError("cutoffs: expected non-empty unique timestamps")
        return Rolling(int(horizon), cutoffs=dates)
    if start_date is None or end_date is None:
        raise ValueError("rolling: provide cutoffs or both start_date and end_date")
    start = _convert_timestamp(start_date, "start_date")
    end = _convert_timestamp(end_date, "end_date")
    if (start.tz is None) != (end.tz is None) or start > end:
        raise ValueError("rolling: incompatible or reversed period boundaries")
    return Rolling(int(horizon), start_date=start, end_date=end)


@dataclass(frozen=True)
class Scenario:
    name: str
    cutoff: TimestampInput | None = None
    forecast_dates: Sequence[TimestampInput] | None = None
    history_windows: Mapping[str, HistoryWindow] = field(default_factory=dict)
    steps: Sequence[ForecastStep] | Rolling | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("scenario name: expected a non-empty string")
        if not isinstance(self.history_windows, Mapping):
            raise ValueError("history_windows: expected a mapping")
        windows = {}
        for ref, duration in self.history_windows.items():
            if not isinstance(ref, str) or not all(ref.partition(".")[::2]):
                raise ValueError("history_windows: expected full table.column references")
            windows[ref] = _check_duration(duration, f"history_windows[{ref!r}]")
        object.__setattr__(self, "history_windows", MappingProxyType(windows))
        if self.steps is None:
            step = ForecastStep(self.cutoff, self.forecast_dates)
            object.__setattr__(self, "cutoff", step.cutoff)
            object.__setattr__(self, "forecast_dates", step.forecast_dates)
            object.__setattr__(self, "steps", (step,))
            return
        if self.cutoff is not None or self.forecast_dates is not None:
            raise ValueError("scenario: provide steps or cutoff/forecast_dates")
        if isinstance(self.steps, Rolling):
            return
        if isinstance(self.steps, (str, bytes, Mapping, set, frozenset)):
            raise ValueError("steps: expected an ordered sequence of ForecastStep")
        try:
            steps = tuple(self.steps)
        except TypeError as exc:
            raise ValueError("steps: expected an ordered sequence of ForecastStep") from exc
        if not steps or any(not isinstance(step, ForecastStep) for step in steps):
            raise ValueError("steps: expected a non-empty sequence of ForecastStep")
        if len({step.cutoff for step in steps}) != len(steps):
            raise ValueError("steps: duplicate cutoff")
        object.__setattr__(self, "steps", steps)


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
