from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import pandas as pd


@dataclass(frozen=True)
class ForecastRequest:
    cutoff: pd.Timestamp
    forecast_dates: tuple[pd.Timestamp, ...]
    targets: tuple[str, ...]


class ForecastAdapter(Protocol):
    """Read a history slice and return named predictions."""

    @property
    def name(self) -> str: ...

    def predict(
        self, history: Mapping[str, pd.DataFrame], request: ForecastRequest, /
    ) -> pd.DataFrame: ...
