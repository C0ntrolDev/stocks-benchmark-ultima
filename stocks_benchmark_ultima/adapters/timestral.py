from collections.abc import Iterable
from importlib import import_module
from pathlib import Path
from typing import Protocol, Self

import numpy as np
import pandas as pd

from ..core.adapter import Adapter
from ..core.contracts import ForecastRequest
from ..core.dataset import History
from ._quantiles import _Quantiles, _forecast_array, _output_quantiles
from ._series import _aligned_covariates, _covariate_refs, _prepare_series, _validate_series
from .device import resolve_device


_LEVELS = (0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
           0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99)


class _Forecaster(Protocol):
    def forecast(self, context, *, prediction_length: int, past_covariates=None): ...


class TimestralAdapter(Adapter):
    """Single-series forecasts with aligned historical numeric covariates."""

    def __init__(self, forecaster: _Forecaster, *, name: str = "timestral",
                 past_covariates: Iterable[str] = (), series: str | None = None,
                 output_col: str = "prediction", quantiles: _Quantiles | None = None) -> None:
        self._quantiles = _output_quantiles(quantiles, output_col, _LEVELS)
        super().__init__(name, {column: float for _, column in self._quantiles})
        self._forecaster = forecaster
        self._past_covariates = _covariate_refs(past_covariates)
        self._series = _validate_series(series)
        self._median_only = quantiles is None

    @classmethod
    def from_pretrained(cls, *, model_id: str = "mistralai/Timestral-209M",
                        device: str = "cpu", name: str = "timestral",
                        revision: str | None = None, cache_dir: str | Path | None = None,
                        local_files_only: bool = False, past_covariates: Iterable[str] = (),
                        series: str | None = None, output_col: str = "prediction",
                        quantiles: _Quantiles | None = None) -> Self:
        device = resolve_device(device)
        sdk = import_module("timestral")
        forecaster = sdk.TimestralForecaster.from_pretrained(
            model_id, device=device, revision=revision, cache_dir=cache_dir,
            local_files_only=local_files_only)
        return cls(forecaster, name=name, past_covariates=past_covariates, series=series,
                   output_col=output_col, quantiles=quantiles)

    def predict(self, history: History, request: ForecastRequest) -> pd.DataFrame:
        ref = self._series or request.anchor
        dates, context, positions = _prepare_series(history, request, ref, dtype=np.float32)
        covariates = _aligned_covariates(history, ref, dates, self._past_covariates)
        kwargs = {}
        if covariates:
            kwargs["past_covariates"] = np.stack(tuple(covariates.values()))[None, :, :]
        horizon = len(request.future_index)
        forecast = self._forecaster.forecast(
            context.reshape(1, 1, -1), prediction_length=horizon, **kwargs)
        if self._median_only and not hasattr(forecast, "median"):
            raise ValueError("expected forecast.median")
        if not self._median_only and not callable(getattr(forecast, "quantile", None)):
            raise ValueError("expected forecast.quantile")
        forecasts = {}
        for level, column in self._quantiles:
            result = forecast.median if self._median_only else forecast.quantile(level)
            values = _forecast_array(result, (1, 1, horizon))
            forecasts[column] = values[0, 0, positions]
        return pd.DataFrame({"target_at": request.forecast_dates, **forecasts})
