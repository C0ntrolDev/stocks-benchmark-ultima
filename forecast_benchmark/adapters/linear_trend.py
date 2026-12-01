import numpy as np
import pandas as pd

from ..core.contracts import ForecastRequest
from ..core.dataset import History
from ._series import _prepare_series


class LinearTrendAdapter:
    """Fit a least-squares trend over existing target observation rows."""

    def __init__(self, name: str = "linear_trend") -> None:
        self.name = name

    def predict(self, history: History, request: ForecastRequest) -> pd.DataFrame:
        values, positions = _prepare_series(history, request)
        if len(values) == 1:
            forecasts = np.repeat(values[0], len(positions))
        else:
            steps = np.arange(len(values), dtype=float)
            centered = steps - steps.mean()
            slope = np.dot(centered, values - values.mean()) / np.dot(centered, centered)
            forecasts = values.mean() + slope * (len(values) + positions - steps.mean())
        return pd.DataFrame({"target_at": request.forecast_dates, request.target: forecasts})
