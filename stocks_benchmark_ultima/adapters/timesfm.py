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


_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


class _Forecaster(Protocol):
    def predict(self, context, *, horizon: int, past_only_covariates=None,
                return_quantiles: bool = False): ...


class TimesFM3Adapter(Adapter):
    """Single-series forecasts from the TimesFM 3 PyTorch forecaster."""

    def __init__(self, forecaster: _Forecaster, *, name: str = "timesfm3",
                 past_covariates: Iterable[str] = (), series: str | None = None,
                 output_col: str = "prediction", quantiles: _Quantiles | None = None) -> None:
        self._quantiles = _output_quantiles(quantiles, output_col, _LEVELS)
        super().__init__(name, {column: float for _, column in self._quantiles})
        self._forecaster = forecaster
        self._past_covariates = _covariate_refs(past_covariates)
        self._series = _validate_series(series)
        self._median_only = quantiles is None

    @classmethod
    def from_pretrained(cls, *, model_id: str = "google/timesfm-3.0-pytorch",
                        device: str = "cpu", name: str = "timesfm3",
                        revision: str | None = None, cache_dir: str | Path | None = None,
                        local_files_only: bool = False, past_covariates: Iterable[str] = (),
                        series: str | None = None, output_col: str = "prediction",
                        quantiles: _Quantiles | None = None) -> Self:
        device = resolve_device(device)
        sdk = import_module("timesfm3")
        forecaster = sdk.TimesFM3Forecaster.from_pretrained(
            model_id, device=device, revision=revision, cache_dir=cache_dir,
            local_files_only=local_files_only, per_core_batch_size=1)
        return cls(forecaster, name=name, past_covariates=past_covariates, series=series,
                   output_col=output_col, quantiles=quantiles)

    def predict(self, history: History, request: ForecastRequest) -> pd.DataFrame:
        ref = self._series or request.anchor
        dates, context, positions = _prepare_series(history, request, ref, dtype=np.float32)
        covariates = _aligned_covariates(history, ref, dates, self._past_covariates)
        kwargs = {}
        if covariates:
            kwargs["past_only_covariates"] = np.stack(tuple(covariates.values()))
        horizon = len(request.future_index)
        if self._median_only:
            output = self._forecaster.predict(context, horizon=horizon, **kwargs)
            values = _forecast_array(getattr(output, "forecast", None), (horizon,))
            forecasts = {self._quantiles[0][1]: values[positions]}
        else:
            output = self._forecaster.predict(context, horizon=horizon, return_quantiles=True, **kwargs)
            values = _forecast_array(getattr(output, "quantiles", None), (horizon, len(_LEVELS)))
            forecasts = {name: values[positions, _LEVELS.index(level)] for level, name in self._quantiles}
        return pd.DataFrame({"target_at": request.forecast_dates, **forecasts})
