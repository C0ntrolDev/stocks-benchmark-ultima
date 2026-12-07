import numpy as np
import pandas as pd

from ..core.adapter import Adapter
from ..core.contracts import ForecastRequest
from ..core.dataset import History
from ._series import _prepare_series, _validate_series


class LinearTrendAdapter(Adapter):
    """Fit a least-squares trend over existing observation rows."""

    def __init__(self, name: str = "linear_trend", *, series: str | None = None,
                 output_col: str = "prediction") -> None:
        super().__init__(name, {output_col: float})
        self._series = _validate_series(series)
        self._output_col = output_col

    def predict(self, history: History, request: ForecastRequest) -> pd.DataFrame:
        _, values, positions = _prepare_series(history, request, self._series or request.anchor)
        if len(values) == 1:
            forecasts = np.repeat(values[0], len(positions))
        else:
            steps = np.arange(len(values), dtype=float)
            centered = steps - steps.mean()
            slope = np.dot(centered, values - values.mean()) / np.dot(centered, centered)
            forecasts = values.mean() + slope * (len(values) + positions - steps.mean())
        return pd.DataFrame({"target_at": request.forecast_dates, self._output_col: forecasts})
