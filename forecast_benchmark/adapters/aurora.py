from collections.abc import Iterable, Mapping
from importlib import import_module
from typing import Any, Protocol

import numpy as np
import pandas as pd

from ..core.contracts import ForecastRequest
from ..core.dataset import TimestampInput
from ._series import _convert_calendar, _prepare_series


class _AuroraModel(Protocol):
    def eval(self) -> object: ...

    def tokenizer(self, text: str, **kwargs: object) -> Mapping[str, Any]: ...

    def generate(self, **kwargs: object) -> Any: ...


class AuroraAdapter:
    """Forecast each target from Aurora samples, optionally with headlines.

    Pass a model from `aurora.load_model(device=...)`, the same `device`,
    the dataset's `time_columns`, and an ordered `calendar` covering history
    and forecast dates. Set `headlines=("news", "headline")` for text input.
    Use distinct names to compare numeric and text configurations.
    """

    def __init__(
        self,
        model: _AuroraModel,
        *,
        time_columns: Mapping[str, str],
        calendar: Iterable[TimestampInput],
        name: str = "aurora",
        headlines: tuple[str, str] | None = None,
        device: str = "cpu",
        num_samples: int = 20,
        inference_token_len: int = 48,
    ) -> None:
        if num_samples <= 0 or inference_token_len <= 0:
            raise ValueError("Aurora sample count and token length must be positive")
        self.name = name
        self._model = model
        self._model.eval()
        self._time_columns = dict(time_columns)
        self._calendar = _convert_calendar(calendar)
        self._headlines = headlines
        self._device = device
        self._num_samples = num_samples
        self._inference_token_len = inference_token_len

    def predict(
        self, history: Mapping[str, pd.DataFrame], request: ForecastRequest
    ) -> pd.DataFrame:
        """Return the median of `num_samples` trajectories at requested dates."""
        torch = import_module("torch")
        text_inputs = self._tokenize_headlines(history)
        predictions = pd.DataFrame({"target_at": list(request.forecast_dates)})

        for target in request.targets:
            context, positions = _prepare_series(
                history, request, target, self._time_columns, self._calendar, dtype=np.float32
            )
            horizon = int(positions.max(axis=0)) + 1
            samples = self._model.generate(
                inputs=torch.as_tensor(context.reshape(1, -1), device=self._device),
                max_output_length=horizon,
                num_samples=self._num_samples,
                inference_token_len=self._inference_token_len,
                **text_inputs,
            )
            paths = np.asarray(samples.detach().cpu().numpy(), dtype=float)
            if paths.shape != (1, self._num_samples, horizon):
                raise ValueError(f"{self.name}: unexpected forecast shape for {target}: {paths.shape}")
            predictions[target] = np.median(paths[0], axis=0)[positions]
        return predictions

    def _tokenize_headlines(self, history: Mapping[str, pd.DataFrame]) -> dict[str, object]:
        if self._headlines is None:
            return {}
        table, column = self._headlines
        if table not in history or column not in history[table].columns:
            raise ValueError(f"{self.name}: missing headline column {table}.{column}")

        headlines = history[table][column].dropna().astype(str).tolist()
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
