from collections.abc import Mapping, Sequence
from typing import TypeAlias

import numpy as np
import pandas as pd

from ..core.metrics import _quantile_level
from ..core.schema import _freeze_schema

_Quantiles: TypeAlias = Sequence[float] | Mapping[float, str]


def _output_quantiles(quantiles: _Quantiles | None, output_col: str,
                      supported: tuple[float, ...] | None = None) -> tuple[tuple[float, str], ...]:
    if quantiles is None:
        _freeze_schema({output_col: float})
        return ((0.5, output_col),)
    if isinstance(quantiles, Mapping):
        entries = ((_quantile_level(level), name) for level, name in quantiles.items())
    elif isinstance(quantiles, (Sequence, np.ndarray, pd.Index)) and not isinstance(quantiles, (str, bytes)):
        levels = (_quantile_level(level) for level in quantiles)
        entries = ((level, f"q{level:g}") for level in levels)
    else:
        raise ValueError("quantiles: expected a sequence or a mapping")
    columns = {}
    levels_seen = set()
    result = []
    for level, name in entries:
        if level in levels_seen:
            raise ValueError(f"quantiles: duplicate level {level!r}")
        if supported is not None and level not in supported:
            raise ValueError(f"quantiles: unsupported level {level!r}; supported levels are {supported!r}")
        if not isinstance(name, str) or name in columns:
            raise ValueError(f"quantiles: invalid or duplicate output column {name!r}")
        columns[name] = float
        levels_seen.add(level)
        result.append((level, name))
    _freeze_schema(columns)
    return tuple(result)


def _forecast_array(values: object, expected_shape: tuple[int, ...]) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    array = np.asarray(values)
    if array.shape != expected_shape or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError(f"unexpected or non-finite forecast shape: {array.shape}; expected {expected_shape}")
    return array
