from collections.abc import Iterable, Mapping, Sequence
from importlib import import_module
from typing import Protocol, Self

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from ..core.contracts import ForecastRequest
from ..core.dataset import TimestampInput
from ._series import _convert_calendar, _prepare_series


class _ChronosPipeline(Protocol):
    def predict_quantiles(
        self,
        inputs: NDArray[np.float32],
        *,
        prediction_length: int,
        quantile_levels: list[float],
    ) -> tuple[Sequence[ArrayLike], object]: ...


class Chronos2Adapter:
    """Forecast each target independently using its Chronos-2 median.

    Use `from_pretrained()` to load weights or pass an existing pipeline.
    Supply the dataset's `time_columns` and an ordered `calendar` covering
    consecutive historical observations and all requested forecast dates.
    """

    def __init__(
        self,
        pipeline: _ChronosPipeline,
        *,
        time_columns: Mapping[str, str],
        calendar: Iterable[TimestampInput],
        name: str = "chronos2",
    ) -> None:
        self.name = name
        self._pipeline = pipeline
        self._time_columns = dict(time_columns)
        self._calendar = _convert_calendar(calendar)

    @classmethod
    def from_pretrained(
        cls,
        *,
        time_columns: Mapping[str, str],
        calendar: Iterable[TimestampInput],
        model_id: str = "amazon/chronos-2",
        device: str = "cpu",
        name: str = "chronos2",
    ) -> Self:
        """Load `model_id` once on the requested `device`, such as CPU or CUDA."""
        chronos = import_module("chronos")
        pipeline = chronos.Chronos2Pipeline.from_pretrained(model_id, device_map=device)
        return cls(pipeline, time_columns=time_columns, calendar=calendar, name=name)

    def predict(
        self, history: Mapping[str, pd.DataFrame], request: ForecastRequest
    ) -> pd.DataFrame:
        """Return only the requested dates from each target's median forecast."""
        predictions = pd.DataFrame({"target_at": list(request.forecast_dates)})
        for target in request.targets:
            context, positions = _prepare_series(
                history, request, target, self._time_columns, self._calendar, dtype=np.float32
            )
            horizon = int(positions.max(axis=0)) + 1
            quantiles, _ = self._pipeline.predict_quantiles(
                context.reshape(1, 1, -1), prediction_length=horizon, quantile_levels=[0.5]
            )
            if len(quantiles) != 1:
                raise ValueError(f"{self.name}: expected one forecast for {target}")
            median = np.asarray(quantiles[0], dtype=float)
            if median.shape != (1, horizon, 1):
                raise ValueError(f"{self.name}: unexpected forecast shape for {target}: {median.shape}")
            predictions[target] = median[0, positions, 0]
        return predictions
