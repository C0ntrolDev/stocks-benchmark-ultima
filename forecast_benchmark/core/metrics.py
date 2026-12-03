from collections.abc import Callable
from typing import TypeAlias

import numpy as np

from .evaluation import Evaluation


Metric: TypeAlias = Callable[[Evaluation], float]


def mae(evaluation: Evaluation) -> float:
    """Return mean absolute error across a model's whole scenario."""
    points = evaluation.predictions
    actual = points["actual"].to_numpy(dtype=np.float64)
    predicted = points["prediction"].to_numpy(dtype=np.float64)
    return float(np.abs(predicted - actual).mean())


def mse(evaluation: Evaluation) -> float:
    """Return mean squared error across a model's whole scenario."""
    points = evaluation.predictions
    actual = points["actual"].to_numpy(dtype=np.float64)
    predicted = points["prediction"].to_numpy(dtype=np.float64)
    return float(np.square(predicted - actual).mean())
