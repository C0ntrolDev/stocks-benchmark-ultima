from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from ..core.contracts import ForecastRequest
from ..core.dataset import History
from ..core.schema import _finite_real


def _validate_series(series: str | None) -> str | None:
    if series is not None and (not isinstance(series, str) or not all(series.partition(".")[::2])):
        raise ValueError("series: expected a table.column reference")
    return series


def _covariate_refs(covariates: Iterable[str]) -> tuple[str, ...]:
    if isinstance(covariates, (str, bytes, Mapping, set, frozenset)):
        raise ValueError("past_covariates: expected ordered full field references")
    try:
        refs = tuple(covariates)
    except TypeError as exc:
        raise ValueError("past_covariates: expected ordered full field references") from exc
    if any(not isinstance(ref, str) or not all(ref.partition(".")[::2]) for ref in refs):
        raise ValueError("past_covariates: expected table.column names")
    if len(set(refs)) != len(refs):
        raise ValueError("past_covariates: duplicate field")
    return refs


def _numeric_series(history: History, ref: str, *, dtype=np.float64) -> tuple[pd.Series, np.ndarray]:
    series = history.series(ref)
    if not len(series) or any(not _finite_real(value) for value in series.array):
        raise ValueError(f"{ref}: expected non-empty finite numeric history")
    try:
        context = series.to_numpy(dtype=dtype, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{ref}: cannot convert history to numeric SDK input") from exc
    if not np.isfinite(context).all():
        raise ValueError(f"{ref}: expected finite history")
    if not series.index.is_unique or not series.index.is_monotonic_increasing:
        raise ValueError(f"{ref}: expected increasing unique history timestamps")
    return series, context


def _prepare_series(history: History, request: ForecastRequest, ref: str, *,
                    dtype=np.float64) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    values, context = _numeric_series(history, ref, dtype=dtype)
    if request.context_end is None or values.index[-1] != request.context_end:
        raise ValueError(f"{ref}: history must end at final target observation on the anchor timeline")
    try:
        future = pd.DatetimeIndex(request.future_index)
        if (future.empty or not future.is_unique or not future.is_monotonic_increasing
                or future[0] <= request.cutoff or future[-1] != max(request.forecast_dates)):
            raise ValueError(f"{ref}: invalid future_index")
        positions = future.get_indexer(pd.Index(request.forecast_dates))
    except (TypeError, OverflowError) as exc:
        raise ValueError(f"{ref}: invalid future_index") from exc
    if (positions < 0).any():
        raise ValueError(f"{ref}: forecast dates missing from future_index")
    return values.index, context, positions


def _aligned_covariates(history: History, ref: str, dates: pd.DatetimeIndex,
                        refs: tuple[str, ...]) -> dict[str, np.ndarray]:
    if ref in refs:
        raise ValueError("past_covariates overlap the forecast series")
    covariates = {}
    for field in refs:
        series, values = _numeric_series(history, field, dtype=np.float32)
        if len(series.index) != len(dates) or not (series.index == dates).all():
            raise ValueError(f"{field}: history timestamps must match {ref}")
        covariates[field] = values
    return covariates
