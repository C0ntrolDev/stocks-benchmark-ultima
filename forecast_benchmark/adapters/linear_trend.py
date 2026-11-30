from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from ..core.contracts import ForecastRequest
from ..core.dataset import TimestampInput
from ._series import _convert_calendar, _prepare_series


class LinearTrendAdapter:
    """Extrapolate a least-squares trend separately for each target.

    Pass the dataset's `time_columns` and an ordered `calendar` covering the
    history and forecast dates. Fits use consecutive observations on that
    calendar. A history with one observation produces a constant forecast.
    """

    def __init__(
        self,
        *,
        time_columns: Mapping[str, str],
        calendar: Iterable[TimestampInput],
        name: str = "linear_trend",
    ) -> None:
        self.name = name
        self._time_columns = dict(time_columns)
        self._calendar = _convert_calendar(calendar)

    def predict(
        self, history: Mapping[str, pd.DataFrame], request: ForecastRequest
    ) -> pd.DataFrame:
        """Fit on the cutoff's history and return the requested forecast steps."""
        predictions = pd.DataFrame({"target_at": list(request.forecast_dates)})

        for target in request.targets:
            values, positions = _prepare_series(
                history, request, target, self._time_columns, self._calendar, dtype=np.float64
            )
            if len(values) == 1:
                predictions[target] = float(values[0])
                continue

            steps = np.arange(len(values), dtype=np.float64)
            mean_step = steps.mean()
            mean_value = values.mean()
            centered_steps = steps - mean_step
            slope = np.dot(centered_steps, values - mean_value) / np.dot(
                centered_steps, centered_steps
            )

            forecast_steps = len(values) + positions
            predictions[target] = mean_value + slope * (forecast_steps - mean_step)

        return predictions
