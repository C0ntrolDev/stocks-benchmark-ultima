import pandas as pd

from ..core.adapter import Adapter
from ..core.contracts import ForecastRequest
from ..core.dataset import History
from ..core.schema import _check_value
from ._series import _validate_series


class LastValueAdapter(Adapter):
    """Repeat the final non-missing observation of the configured series."""

    def __init__(self, name: str = "last_value", *, series: str | None = None,
                 output_col: str = "prediction") -> None:
        super().__init__(name, {output_col: float})
        self._series = _validate_series(series)
        self._output_col = output_col

    def predict(self, history: History, request: ForecastRequest) -> pd.DataFrame:
        ref = self._series or request.anchor
        values = history.series(ref).dropna()
        if values.empty:
            raise ValueError(f"{ref}: no observations")
        value = values.iloc[-1]
        _check_value(value, float, ref)
        return pd.DataFrame({"target_at": request.forecast_dates, self._output_col: value})
