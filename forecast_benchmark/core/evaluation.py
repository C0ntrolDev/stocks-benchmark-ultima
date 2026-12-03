"""Inputs supplied to a metric for one model and scenario."""

from collections.abc import Iterator
from dataclasses import dataclass

import pandas as pd

from .contracts import ForecastRequest, Scenario
from .dataset import Dataset, History


@dataclass(frozen=True)
class EvaluationStep:
    request: ForecastRequest
    history: History
    _predictions: pd.DataFrame

    @property
    def predictions(self) -> pd.DataFrame:
        return self._predictions.copy(deep=True)


@dataclass(frozen=True)
class Evaluation:
    model: str
    target: str
    scenario: Scenario
    _predictions: pd.DataFrame
    _requests: tuple[ForecastRequest, ...]
    _dataset: Dataset

    @property
    def predictions(self) -> pd.DataFrame:
        return self._predictions.copy(deep=True)

    def steps(self) -> Iterator[EvaluationStep]:
        for request in sorted(self._requests, key=lambda item: item.cutoff):
            try:
                history = self._dataset.slice(request.cutoff, self.scenario.history_windows)
                points = self._predictions[self._predictions["cutoff"] == request.cutoff]
                yield EvaluationStep(request, history, points.drop(columns="cutoff").reset_index(drop=True).copy())
            except ValueError as exc:
                raise ValueError(f"Scenario {self.scenario.name!r}, cutoff {request.cutoff}: {exc}") from exc
