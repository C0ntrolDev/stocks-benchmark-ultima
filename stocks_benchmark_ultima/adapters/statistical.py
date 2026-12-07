import numpy as np
import pandas as pd

from ..core.adapter import Adapter
from ..core.contracts import ForecastRequest
from ..core.dataset import History
from ..core.schema import _is_integral
from ._series import _numeric_series, _validate_series


class _StatisticAdapter(Adapter):
    def __init__(self, window_size: int | None, name: str, series: str | None,
                 output_col: str) -> None:
        if window_size is not None and (
            not _is_integral(window_size) or window_size <= 0
        ):
            raise ValueError("window_size: expected a positive integer or None")
        super().__init__(name, {output_col: float})
        self.window_size = window_size
        self._series = _validate_series(series)
        self._output_col = output_col

    def _predict_statistic(self, history: History, request: ForecastRequest, statistic) -> pd.DataFrame:
        ref = self._series or request.anchor
        _, values = _numeric_series(history, ref)
        if self.window_size is not None:
            values = values[-self.window_size:]
        value = statistic(values)
        if not np.isfinite(value):
            raise ValueError(f"{ref}: expected a finite statistic")
        return pd.DataFrame({"target_at": request.forecast_dates, self._output_col: value})


class MeanAdapter(_StatisticAdapter):
    """Repeat the mean of all permitted history, or its last window_size rows."""

    def __init__(self, window_size: int | None = None, name: str = "mean", *,
                 series: str | None = None, output_col: str = "prediction") -> None:
        super().__init__(window_size, name, series, output_col)

    def predict(self, history: History, request: ForecastRequest) -> pd.DataFrame:
        return self._predict_statistic(history, request, np.mean)


class MedianAdapter(_StatisticAdapter):
    """Repeat the median of all permitted history, or its last window_size rows."""

    def __init__(self, window_size: int | None = None, name: str = "median", *,
                 series: str | None = None, output_col: str = "prediction") -> None:
        super().__init__(window_size, name, series, output_col)

    def predict(self, history: History, request: ForecastRequest) -> pd.DataFrame:
        return self._predict_statistic(history, request, np.median)
