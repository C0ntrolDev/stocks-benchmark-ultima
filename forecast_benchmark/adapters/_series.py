import numpy as np
import pandas as pd

from ..core.contracts import ForecastRequest
from ..core.dataset import History


def _same_dates(left: pd.DatetimeIndex, right: pd.DatetimeIndex) -> bool:
    if (left.tz is None) != (right.tz is None):
        return False
    if left.tz is not None:
        left, right = left.tz_convert("UTC"), right.tz_convert("UTC")
    return left.as_unit("ns").equals(right.as_unit("ns"))


def _numeric_series(history: History, ref: str, *, dtype=np.float64):
    values = history.series(ref)
    if (not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values)
            or pd.api.types.is_complex_dtype(values)):
        raise ValueError(f"{ref}: expected numeric history")
    context = values.to_numpy(dtype=dtype, na_value=np.nan)
    if not len(context) or not np.isfinite(context).all():
        raise ValueError(f"{ref}: expected non-empty finite history")
    if not values.index.is_unique or not values.index.is_monotonic_increasing:
        raise ValueError(f"{ref}: expected increasing unique history timestamps")
    return values, context


def _prepare_series(history: History, request: ForecastRequest, *, dtype=np.float64):
    values, context = _numeric_series(history, request.target, dtype=dtype)
    if request.context_end is None or values.index[-1] != request.context_end:
        raise ValueError(f"{request.target}: history must end at final target observation before cutoff")
    positions = pd.DatetimeIndex(request.future_index).get_indexer(request.forecast_dates)
    if (positions < 0).any():
        raise ValueError(f"{request.target}: forecast dates missing from future_index")
    return context, positions
