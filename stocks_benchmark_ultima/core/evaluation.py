"""Context supplied to a metric for one model and scenario."""

from collections.abc import Iterator
from dataclasses import dataclass

import pandas as pd

from .contracts import ForecastRequest, Scenario
from .dataset import Dataset, History
from .schema import Schema


@dataclass(frozen=True)
class EvaluationStep:
    request: ForecastRequest
    history: History
    predictions: pd.DataFrame
    actuals: pd.DataFrame
    realized: pd.DataFrame
    dataset: Dataset


@dataclass(frozen=True)
class Evaluation:
    model: str
    anchor: str
    scenario: Scenario
    predictions_schema: Schema
    actuals_schema: Schema
    dataset: Dataset
    _predictions: pd.DataFrame
    _actuals: pd.DataFrame
    _requests: tuple[ForecastRequest, ...]

    @property
    def predictions(self) -> pd.DataFrame:
        return self._predictions.copy(deep=True)

    @property
    def actuals(self) -> pd.DataFrame:
        return self._actuals.copy(deep=True)

    def steps(self) -> Iterator[EvaluationStep]:
        table = self.anchor.partition(".")[0]
        for request in sorted(self._requests, key=lambda item: item.cutoff):
            mask = self._predictions["cutoff"] == request.cutoff
            yield EvaluationStep(
                request=request,
                history=self.dataset.slice(request.cutoff, self.scenario.history_windows),
                predictions=self._predictions.loc[mask].drop(columns="cutoff").reset_index(drop=True),
                actuals=self._actuals.loc[mask].drop(columns="cutoff").reset_index(drop=True),
                realized=self.dataset.window(table, after=request.cutoff, through=max(request.forecast_dates)),
                dataset=self.dataset,
            )
