from collections.abc import Mapping
from importlib import import_module
from typing import Any, Protocol, Self

import numpy as np
import pandas as pd

from ..core.adapter import Adapter
from ..core.contracts import ForecastRequest
from ..core.dataset import History
from ..core.schema import _is_integral
from ._quantiles import _Quantiles, _forecast_array, _output_quantiles
from ._series import _prepare_series, _validate_series
from .device import resolve_device


class _AuroraModel(Protocol):
    def eval(self) -> object: ...

    def tokenizer(self, text: str, **kwargs: object) -> Mapping[str, Any]: ...

    def generate(self, **kwargs: object) -> Any: ...


class AuroraAdapter(Adapter):
    """Aurora samples for one target, optionally conditioned on headlines.

    Load placement belongs to from_pretrained; wrapping a model never moves it.
    """

    def __init__(
        self,
        model: _AuroraModel,
        *,
        name: str = "aurora",
        headlines: tuple[str, str] | None = None,
        device: str | None = None,
        num_samples: int = 20,
        inference_token_len: int = 48,
        series: str | None = None,
        output_col: str = "prediction",
        quantiles: _Quantiles | None = None,
    ) -> None:
        for parameter, value in (("num_samples", num_samples), ("inference_token_len", inference_token_len)):
            if not _is_integral(value) or value <= 0:
                raise ValueError(f"Aurora {parameter} must be a positive integer")
        actual = _model_device(model)
        requested = actual if device is None else resolve_device(device)
        if _canonical_device(requested) != _canonical_device(actual):
            raise ValueError(f"Aurora model device {actual!r} does not match requested {requested!r}")
        device = _canonical_device(actual)
        if headlines is not None and (not isinstance(headlines, tuple) or len(headlines) != 2
                                      or any(not isinstance(value, str) or not value for value in headlines)):
            raise ValueError("headlines: expected (table, column)")
        self._quantiles = _output_quantiles(quantiles, output_col)
        super().__init__(name, {column: float for _, column in self._quantiles})
        self._series = _validate_series(series)
        self._median_only = quantiles is None
        self._model = model
        self._model.eval()
        self._headlines = headlines
        self._device = device
        self._num_samples = int(num_samples)
        self._inference_token_len = int(inference_token_len)

    @classmethod
    def from_pretrained(
        cls,
        *,
        device: str = "cpu",
        name: str = "aurora",
        headlines: tuple[str, str] | None = None,
        num_samples: int = 20,
        inference_token_len: int = 48,
        series: str | None = None,
        output_col: str = "prediction",
        quantiles: _Quantiles | None = None,
    ) -> Self:
        """Load weights once, using the same device policy as Chronos-2."""
        device = resolve_device(device)
        aurora = import_module("aurora")
        model = aurora.load_model(device=device)
        return cls(
            model, device=device,
            name=name, headlines=headlines, num_samples=num_samples,
            inference_token_len=inference_token_len, series=series, output_col=output_col,
            quantiles=quantiles,
        )

    def predict(self, history: History, request: ForecastRequest) -> pd.DataFrame:
        _, context, positions = _prepare_series(history, request, self._series or request.anchor, dtype=np.float32)
        # Verify ownership again if external code moved shared weights.
        if _canonical_device(_model_device(self._model)) != _canonical_device(self._device):
            raise ValueError("Aurora model device changed after adapter construction")
        torch = import_module("torch")
        text_inputs = self._tokenize_headlines(history)
        horizon = len(request.future_index)
        samples = self._model.generate(
            inputs=torch.as_tensor(context.reshape(1, -1), device=self._device),
            max_output_length=horizon, num_samples=self._num_samples,
            inference_token_len=self._inference_token_len, **text_inputs)
        paths = _forecast_array(samples, (1, self._num_samples, horizon))
        if self._median_only:
            forecasts = {self._quantiles[0][1]: np.median(paths[0], axis=0)[positions]}
        else:
            forecasts = {
                name: np.quantile(paths[0], level, axis=0)[positions]
                for level, name in self._quantiles
            }
        return pd.DataFrame({"target_at": request.forecast_dates, **forecasts})

    def _tokenize_headlines(self, history: History) -> dict[str, object]:
        if self._headlines is None:
            return {}
        table, column = self._headlines
        headlines = history.series(f"{table}.{column}").dropna().astype(str).tolist()
        if not headlines:
            return {}
        text = "\n".join(reversed(headlines))
        encoded = self._model.tokenizer(
            text, padding="max_length", truncation=True, max_length=125, return_tensors="pt"
        )
        inputs = {
            "text_input_ids": encoded["input_ids"].to(self._device),
            "text_attention_mask": encoded["attention_mask"].to(self._device),
        }
        if "token_type_ids" in encoded:
            inputs["text_token_type_ids"] = encoded["token_type_ids"].to(self._device)
        return inputs


def _canonical_device(device: str) -> str:
    if device == "cuda":
        torch = import_module("torch")
        return f"cuda:{torch.cuda.current_device()}"
    return device


def _model_device(model: object) -> str:
    """Inspect model placement without importing torch or changing weights."""
    device = getattr(model, "device", None)
    # torch.device stringifies; arbitrary dynamic mock attributes do not qualify.
    if isinstance(device, str) or type(device).__module__ == "torch":
        return resolve_device(str(device))
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        try:
            devices = {str(parameter.device) for parameter in parameters()}
        except (TypeError, AttributeError) as exc:
            raise ValueError("Aurora: cannot infer model device") from exc
        if len(devices) == 1:
            return resolve_device(devices.pop())
    raise ValueError("Aurora: cannot infer a single model device; expose model.device or parameters()")
