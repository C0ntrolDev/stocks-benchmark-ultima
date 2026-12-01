from numbers import Integral

import numpy as np
import pandas as pd

from ..core.contracts import ForecastRequest
from ..core.dataset import History
from ._series import _numeric_series


def _validate_window_size(window_size: int | None) -> None:
    if window_size is not None and (
        isinstance(window_size, bool) or not isinstance(window_size, Integral) or window_size <= 0
    ):
        raise ValueError("window_size: expected a positive integer or None")


def _predict_statistic(history, request, window_size, statistic):
    _, values = _numeric_series(history, request.target)
    if window_size is not None:
        values = values[-window_size:]
    value = statistic(values)
    if not np.isfinite(value):
        raise ValueError(f"{request.target}: expected a finite statistic")
    return pd.DataFrame({"target_at": request.forecast_dates, request.target: value})


class MeanAdapter:
    """Repeat the mean of all permitted target history, or its last window_size rows."""

    def __init__(self, window_size: int | None = None, name: str = "mean") -> None:
        _validate_window_size(window_size)
        self.window_size = window_size
        self.name = name

    def predict(self, history: History, request: ForecastRequest) -> pd.DataFrame:
        return _predict_statistic(history, request, self.window_size, np.mean)


class MedianAdapter:
    """Repeat the median of all permitted target history, or its last window_size rows."""

    def __init__(self, window_size: int | None = None, name: str = "median") -> None:
        _validate_window_size(window_size)
        self.window_size = window_size
        self.name = name

    def predict(self, history: History, request: ForecastRequest) -> pd.DataFrame:
        return _predict_statistic(history, request, self.window_size, np.median)
