import pandas as pd

from ..core.contracts import ForecastRequest
from ..core.dataset import History, _check_finite_number


class LastValueAdapter:
    """Repeat the final non-missing observation of the requested target."""

    def __init__(self, name: str = "last_value") -> None:
        self.name = name

    def predict(self, history: History, request: ForecastRequest) -> pd.DataFrame:
        values = history.series(request.target).dropna()
        if values.empty:
            raise ValueError(f"{request.target}: no observations")
        value = _check_finite_number(values.iloc[-1], request.target)
        return pd.DataFrame({"target_at": request.forecast_dates, request.target: value})
