from collections.abc import Iterable, Mapping
from importlib import import_module
from pathlib import Path
from typing import Protocol, Self

import numpy as np
import pandas as pd

from ..core.contracts import ForecastRequest
from ..core.dataset import History
from ._series import _numeric_series, _prepare_series, _same_dates
from .device import resolve_device


class _Forecaster(Protocol):
    def predict(self, context, *, horizon: int, past_only_covariates=None): ...


class TimesFM3Adapter:
    """Single-target median from the TimesFM 3 PyTorch forecaster."""

    def __init__(self, forecaster: _Forecaster, *, name: str = "timesfm3",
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
        self.name, self._forecaster, self._past_covariates = name, forecaster, refs

    @classmethod
    def from_pretrained(cls, *, model_id: str = "google/timesfm-3.0-pytorch",
                        device: str = "cpu", name: str = "timesfm3",
                        revision: str | None = None, cache_dir: str | Path | None = None,
                        local_files_only: bool = False,
                        past_covariates: Iterable[str] = ()) -> Self:
        device = resolve_device(device)
        sdk = import_module("timesfm3")
        forecaster = sdk.TimesFM3Forecaster.from_pretrained(
            model_id, device=device, revision=revision, cache_dir=cache_dir,
            local_files_only=local_files_only, per_core_batch_size=1)
        return cls(forecaster, name=name, past_covariates=past_covariates)

    def predict(self, history: History, request: ForecastRequest) -> pd.DataFrame:
        if request.target in self._past_covariates:
            raise ValueError("past_covariates overlap requested target")
        context, positions = _prepare_series(history, request, dtype=np.float32)
        target_dates = history.series(request.target).index
        covariates = []
        for ref in self._past_covariates:
            series, values = _numeric_series(history, ref, dtype=np.float32)
            if not _same_dates(target_dates, series.index):
                raise ValueError(f"{ref}: history timestamps must match {request.target}")
            covariates.append(values)
        kwargs = {}
        if covariates:
            kwargs["past_only_covariates"] = np.stack(covariates)
        horizon = len(request.future_index)
        output = self._forecaster.predict(context, horizon=horizon, **kwargs)
        median = getattr(output, "forecast", None)
        if hasattr(median, "detach"):
            median = median.detach().cpu().numpy()
        median = np.asarray(median)
        if (median.shape != (horizon,) or median.dtype.kind not in "iuf"
                or not np.isfinite(median).all()):
            raise ValueError(f"unexpected or non-finite forecast shape: {median.shape}")
        return pd.DataFrame({"target_at": request.forecast_dates,
                             request.target: median[positions]})
