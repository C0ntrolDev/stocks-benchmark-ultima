from collections.abc import Callable
from typing import TypeAlias

from .evaluation import Evaluation


Metric: TypeAlias = Callable[[Evaluation], float]


def mae(evaluation: Evaluation) -> float:
    """Return mean absolute error across a model's whole scenario."""
    points = evaluation.predictions
    return float((points["prediction"] - points["actual"]).abs().mean())


def mse(evaluation: Evaluation) -> float:
    """Return mean squared error across a model's whole scenario."""
    points = evaluation.predictions
    return float(((points["prediction"] - points["actual"]) ** 2).mean())
