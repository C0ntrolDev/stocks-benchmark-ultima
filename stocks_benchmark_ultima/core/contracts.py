from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, Protocol

import pandas as pd

from .dataset import History, HistoryWindow, TimestampInput, _check_history_window, _convert_timestamp
from .schema import Schema, _is_integral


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
    steps_ahead: int
    cutoffs: tuple[pd.Timestamp, ...] | None = None
    start_date: pd.Timestamp | None = None
    end_date: pd.Timestamp | None = None
    target_dates: Literal["all", "last"] = "all"

    def __post_init__(self) -> None:
        count = self.steps_ahead
        if not _is_integral(count) or count <= 0:
            raise ValueError("steps_ahead: expected a positive integer")
        object.__setattr__(self, "steps_ahead", int(count))
        if not isinstance(self.target_dates, str) or self.target_dates not in ("all", "last"):
            raise ValueError("target_dates: expected 'all' or 'last'")
        if self.cutoffs is not None:
            if self.start_date is not None or self.end_date is not None:
                raise ValueError("rolling: choose cutoffs or start_date/end_date")
            if isinstance(self.cutoffs, (str, bytes, Mapping, set, frozenset)):
                raise ValueError("cutoffs: expected an ordered sequence")
            try:
                dates = tuple(_convert_timestamp(value, "cutoffs") for value in self.cutoffs)
            except TypeError as exc:
                raise ValueError("cutoffs: expected an ordered sequence") from exc
            if not dates or len(set(dates)) != len(dates):
                raise ValueError("cutoffs: expected non-empty unique timestamps")
            object.__setattr__(self, "cutoffs", dates)
            return
        if self.start_date is None or self.end_date is None:
            raise ValueError("rolling: provide cutoffs or both start_date and end_date")
        start = _convert_timestamp(self.start_date, "start_date")
        end = _convert_timestamp(self.end_date, "end_date")
        if (start.tz is None) != (end.tz is None) or start > end:
            raise ValueError("rolling: incompatible or reversed period boundaries")
        object.__setattr__(self, "start_date", start)
        object.__setattr__(self, "end_date", end)


def rolling(
    *,
    steps_ahead: int,
    cutoffs: Sequence[TimestampInput] | None = None,
    start_date: TimestampInput | None = None,
    end_date: TimestampInput | None = None,
    target_dates: Literal["all", "last"] = "all",
) -> Rolling:
    """Describe forecasts over observed anchor rows following each cutoff."""
    return Rolling(steps_ahead, cutoffs, start_date, end_date, target_dates)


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
        for ref, window in self.history_windows.items():
            if not isinstance(ref, str) or not all(ref.partition(".")[::2]):
                raise ValueError("history_windows: expected full table.column references")
            windows[ref] = _check_history_window(window, f"history_windows[{ref!r}]")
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
    anchor: str
    forecast_dates: tuple[pd.Timestamp, ...]
    future_index: tuple[pd.Timestamp, ...]
    context_end: pd.Timestamp | None


class ForecastAdapter(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def output_schema(self) -> Schema: ...

    def predict(self, history: History, request: ForecastRequest, /) -> pd.DataFrame: ...
