from collections.abc import Iterable
from importlib import import_module
from typing import Protocol, Self

import numpy as np
import pandas as pd

from ..core.adapter import Adapter
from ..core.contracts import ForecastRequest
from ..core.dataset import History
from ._quantiles import _Quantiles, _forecast_array, _output_quantiles
from ._series import _aligned_covariates, _covariate_refs, _prepare_series, _validate_series
from .device import resolve_device


class _QuantilePredictor(Protocol):
    def predict_quantiles(self, inputs, *, prediction_length: int, quantile_levels: list[float]): ...


class Chronos2Adapter(Adapter):
    """Single-series forecasts with optional aligned historical covariates."""

    def __init__(self, pipeline: _QuantilePredictor, *, name: str = "chronos2",
                 past_covariates: Iterable[str] = (), series: str | None = None,
                 output_col: str = "prediction", quantiles: _Quantiles | None = None) -> None:
        self._quantiles = _output_quantiles(quantiles, output_col)
        super().__init__(name, {column: float for _, column in self._quantiles})
        self._pipeline = pipeline
        self._past_covariates = _covariate_refs(past_covariates)
        self._series = _validate_series(series)

    @classmethod
    def from_pretrained(cls, *, model_id: str = "amazon/chronos-2", device: str = "cpu",
                        name: str = "chronos2", past_covariates: Iterable[str] = (),
                        series: str | None = None, output_col: str = "prediction",
                        quantiles: _Quantiles | None = None) -> Self:
        device = resolve_device(device)
        sdk = import_module("chronos")
        pipeline = sdk.Chronos2Pipeline.from_pretrained(model_id, device_map=device)
        return cls(pipeline, name=name, past_covariates=past_covariates, series=series,
                   output_col=output_col, quantiles=quantiles)

    def predict(self, history: History, request: ForecastRequest) -> pd.DataFrame:
        ref = self._series or request.anchor
        dates, context, positions = _prepare_series(history, request, ref, dtype=np.float32)
        covariates = _aligned_covariates(history, ref, dates, self._past_covariates)
        inputs = context.reshape(1, 1, -1)
        if covariates:
            inputs = [{"target": context.reshape(1, -1), "past_covariates": covariates}]
        horizon = len(request.future_index)
        levels = [level for level, _ in self._quantiles]
        quantiles, _ = self._pipeline.predict_quantiles(
            inputs, prediction_length=horizon, quantile_levels=levels)
        if not isinstance(quantiles, (list, tuple)) or len(quantiles) != 1:
            raise ValueError("expected one forecast group")
        values = _forecast_array(quantiles[0], (1, horizon, len(levels)))
        return pd.DataFrame({
            "target_at": request.forecast_dates,
            **{name: values[0, positions, i] for i, (_, name) in enumerate(self._quantiles)},
        })
