from collections.abc import Iterable, Mapping
from importlib import import_module
from typing import Protocol, Self

import numpy as np
import pandas as pd

from ..core.contracts import ForecastRequest
from ..core.dataset import History
from ._series import _numeric_series, _prepare_series
from .device import resolve_device


class _QuantilePredictor(Protocol):
    def predict_quantiles(self, inputs, *, prediction_length: int, quantile_levels: list[float]): ...


class Chronos2Adapter:
    """Single-target median forecast with optional aligned historical covariates."""

    def __init__(self, pipeline: _QuantilePredictor, *, name: str = "chronos2",
                 past_covariates: Iterable[str] = ()) -> None:
        if isinstance(past_covariates, (str, bytes, Mapping, set, frozenset)):
            raise ValueError("past_covariates: expected ordered full field references")
        try:
            refs = tuple(past_covariates)
        except TypeError as exc:
            raise ValueError("past_covariates: expected ordered full field references") from exc
        if any(not isinstance(ref, str) or not all(ref.partition(".")[::2]) for ref in refs):
            raise ValueError("past_covariates: expected table.column names")
        if len(set(refs)) != len(refs):
            raise ValueError("past_covariates: duplicate field")
        self.name, self._pipeline, self._past_covariates = name, pipeline, refs

    @classmethod
    def from_pretrained(cls, *, model_id: str = "amazon/chronos-2", device: str = "cpu",
                        name: str = "chronos2", past_covariates: Iterable[str] = ()) -> Self:
        device = resolve_device(device)
        sdk = import_module("chronos")
        pipeline = sdk.Chronos2Pipeline.from_pretrained(model_id, device_map=device)
        return cls(pipeline, name=name, past_covariates=past_covariates)

    def predict(self, history: History, request: ForecastRequest) -> pd.DataFrame:
        if request.target in self._past_covariates:
            raise ValueError("past_covariates overlap requested target")
        context, positions = _prepare_series(history, request, dtype=np.float32)
        inputs = context.reshape(1, 1, -1)
        covariates = {}
        target_dates = history.series(request.target).index
        for ref in self._past_covariates:
            series, values = _numeric_series(history, ref, dtype=np.float32)
            if not _same_dates(target_dates, series.index):
                raise ValueError(f"{ref}: history timestamps must match {request.target}")
            covariates[ref] = values
        if covariates:
            inputs = [{"target": context.reshape(1, -1), "past_covariates": covariates}]
        horizon = len(request.future_index)
        quantiles, _ = self._pipeline.predict_quantiles(
            inputs, prediction_length=horizon, quantile_levels=[0.5])
        if len(quantiles) != 1:
            raise ValueError("expected one forecast group")
        median = quantiles[0]
        if hasattr(median, "detach"):
            median = median.detach().cpu().numpy()
        median = np.asarray(median, dtype=float)
        if median.shape != (1, horizon, 1) or not np.isfinite(median).all():
            raise ValueError(f"unexpected or non-finite forecast shape: {median.shape}")
        return pd.DataFrame({"target_at": request.forecast_dates,
                             request.target: median[0, positions, 0]})


def _same_dates(left: pd.DatetimeIndex, right: pd.DatetimeIndex) -> bool:
    if (left.tz is None) != (right.tz is None):
        return False
    if left.tz is not None:
        left, right = left.tz_convert("UTC"), right.tz_convert("UTC")
    return left.as_unit("ns").equals(right.as_unit("ns"))
