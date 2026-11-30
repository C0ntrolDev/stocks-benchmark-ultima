from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import pandas as pd


@dataclass(frozen=True)
class ForecastRequest:
    """Specify a cutoff, exact future timestamps, and `table.column` targets."""

    cutoff: pd.Timestamp
    forecast_dates: tuple[pd.Timestamp, ...]
    targets: tuple[str, ...]


class ForecastAdapter(Protocol):
    """Give each adapter a unique name and implement `predict(history, request)`.

    Read the cutoff's history tables without mutating them. Return one row
    per requested date with a `target_at` column and one finite numeric
    column per requested target. Keep each target in its original units.
    """

    @property
    def name(self) -> str: ...

    def predict(
        self, history: Mapping[str, pd.DataFrame], request: ForecastRequest, /
    ) -> pd.DataFrame: ...
