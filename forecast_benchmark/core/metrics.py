from collections.abc import Callable
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray


Metric: TypeAlias = Callable[[NDArray[np.float64], NDArray[np.float64]], float]


def mae(y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
    """Return mean absolute error for aligned observed and predicted values."""
    return float(abs(y_true - y_pred).mean())


def mse(y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
    """Return mean squared error for aligned observed and predicted values."""
    return float(np.square(y_true - y_pred).mean())
