from collections.abc import Mapping

import pandas as pd

from ..core.contracts import ForecastRequest
from ..core.dataset import _check_finite_number
from ._series import _get_target


class LastValueAdapter:
    """Repeat the last observed value of each target on all requested dates.

    Use `LastValueAdapter()` as a baseline. It skips missing values and raises
    if a target has no observations in the cutoff's history.
    """

    def __init__(self, name: str = "last_value") -> None:
        self.name = name

    def predict(
        self, history: Mapping[str, pd.DataFrame], request: ForecastRequest
    ) -> pd.DataFrame:
        """Return a constant forecast per target from the supplied history."""
        columns: dict[str, object] = {"target_at": list(request.forecast_dates)}
        for target in request.targets:
            _, values = _get_target(history, target)
            observed = values.dropna()
            if observed.empty:
                raise ValueError(f"{self.name}: {target} has no observations at {request.cutoff}")
            columns[target] = _check_finite_number(observed.iloc[-1], target)
        return pd.DataFrame(columns)
