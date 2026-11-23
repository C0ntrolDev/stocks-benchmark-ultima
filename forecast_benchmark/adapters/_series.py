from collections.abc import Iterable, Mapping
from typing import TypeVar

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..core.contracts import ForecastRequest
from ..core.dataset import TimestampInput, _convert_time_column


_Float = TypeVar("_Float", np.float32, np.float64)


def _get_target(
    history: Mapping[str, pd.DataFrame], target: str
) -> tuple[str, pd.Series]:
    table, _, column = target.partition(".")
    if table not in history or column not in history[table].columns:
        raise ValueError(f"{target}: missing history column")
    return table, history[table][column]


def _convert_calendar(dates: Iterable[TimestampInput]) -> pd.DatetimeIndex:
    calendar = _convert_time_column(pd.Series(list(dates), dtype=object), "calendar")
    if calendar.empty or not calendar.is_unique or not calendar.is_monotonic_increasing:
        raise ValueError("calendar: expected increasing, unique timestamps")
    return calendar


def _prepare_series(
    history: Mapping[str, pd.DataFrame],
    request: ForecastRequest,
    target: str,
    time_columns: Mapping[str, str],
    calendar: pd.DatetimeIndex,
    *,
    dtype: type[_Float],
) -> tuple[NDArray[_Float], NDArray[np.intp]]:
    table, values = _get_target(history, target)
    time_column = time_columns.get(table)
    if time_column is None or time_column not in history[table].columns:
        raise ValueError(f"{target}: missing time column configuration")
    observed = _convert_time_column(history[table][time_column], f"{table}.{time_column}")
    observed_steps = calendar.get_indexer(observed)
    if not len(observed_steps) or (observed_steps < 0).any() or (np.diff(observed_steps) != 1).any():
        raise ValueError(f"{target}: history must cover consecutive dates in the calendar")

    future_steps = calendar.get_indexer(pd.Index(request.forecast_dates))
    positions = future_steps - observed_steps[-1] - 1
    if (positions < 0).any():
        raise ValueError(f"{target}: forecast dates must follow history and belong to the calendar")

    if (
        not pd.api.types.is_numeric_dtype(values)
        or pd.api.types.is_bool_dtype(values)
        or pd.api.types.is_complex_dtype(values)
    ):
        raise ValueError(f"{target}: expected numeric history")
    context = values.to_numpy(dtype=dtype, na_value=np.nan)
    if not np.isfinite(context).all():
        raise ValueError(f"{target}: expected finite history")
    return context, positions
