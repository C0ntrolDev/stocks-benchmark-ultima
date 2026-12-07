from collections.abc import Mapping, Sequence
from decimal import Decimal
from math import isfinite
from numbers import Integral, Rational, Real
from types import MappingProxyType
from typing import TypeAlias

import numpy as np
import pandas as pd


Schema: TypeAlias = Mapping[str, type]
_RESERVED = frozenset({"model", "scenario", "cutoff", "target_at"})
_BOOL = (bool, np.bool_)


def _check_column_name(name: object) -> None:
    if not isinstance(name, str) or not name.strip() or name in _RESERVED:
        raise ValueError(f"Invalid or reserved column name {name!r}")


def _freeze_schema(schema: Schema) -> Schema:
    if not isinstance(schema, Mapping) or not schema:
        raise ValueError("Expected a mapping of column names to Python types with at least one column")
    for name, dtype in schema.items():
        _check_column_name(name)
        if not isinstance(dtype, type):
            raise ValueError(f"{name}: expected a Python type, got {dtype!r}")
    return MappingProxyType(dict(schema))


def schema_after_rename(schema: Schema, mapping: Mapping[str, str] | None = None, /, **kwargs: str) -> Schema:
    if mapping is not None and not isinstance(mapping, Mapping):
        raise ValueError("rename: expected a mapping")
    changes = dict(mapping) if mapping is not None else {}
    if changes.keys() & kwargs.keys():
        raise ValueError("rename: column specified more than once")
    changes.update(kwargs)
    if not changes:
        raise ValueError("rename: expected at least one column")
    for source, dest in changes.items():
        if not isinstance(source, str) or source not in schema:
            raise ValueError(f"Unknown column {source!r}")
        _check_column_name(dest)
    renamed = {changes.get(name, name): dtype for name, dtype in schema.items()}
    if len(renamed) != len(schema):
        raise ValueError("rename: duplicate output columns")
    return MappingProxyType(renamed)


def schema_after_select(schema: Schema, columns: Sequence[str]) -> Schema:
    _check_columns(schema, columns)
    return MappingProxyType({name: schema[name] for name in columns})


def schema_after_drop(schema: Schema, columns: Sequence[str], *, allow_empty: bool = False) -> Schema:
    _check_columns(schema, columns)
    kept = {name: dtype for name, dtype in schema.items() if name not in columns}
    if not kept and not allow_empty:
        raise ValueError("drop: at least one output column must remain")
    return MappingProxyType(kept)


def schema_after_derive(schema: Schema, name: str, dtype: type) -> Schema:
    _check_column_name(name)
    if name in schema:
        raise ValueError(f"derive: column {name!r} already exists")
    if not isinstance(dtype, type):
        raise ValueError(f"{name}: expected a Python type, got {dtype!r}")
    return MappingProxyType({**schema, name: dtype})


def _check_columns(schema: Schema, columns: Sequence[str]) -> None:
    if not columns:
        raise ValueError("Expected at least one column")
    for name in columns:
        if not isinstance(name, str) or name not in schema:
            raise ValueError(f"Unknown column {name!r}")
    if len(set(columns)) != len(columns):
        raise ValueError("Expected unique columns")


def _is_missing(value: object) -> bool:
    # Custom values can be containers; pd.isna returns an array for some of them.
    missing = pd.isna(value)
    return isinstance(missing, _BOOL) and bool(missing)


def _is_integral(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, (*_BOOL, np.timedelta64))


def _finite_real(value: object) -> bool:
    if isinstance(value, (*_BOOL, np.timedelta64)):
        return False
    if isinstance(value, Decimal):
        return value.is_finite()
    if isinstance(value, Rational):
        return True
    if isinstance(value, np.floating):
        return bool(np.isfinite(value))
    if isinstance(value, Real):
        try:
            return isfinite(value)
        except (OverflowError, ValueError):
            return False
    return False


def _check_value(value: object, dtype: type, label: str) -> None:
    if dtype is float:
        if not _finite_real(value):
            raise ValueError(f"{label}: expected a finite number, got {value!r}")
        return
    if dtype is int:
        valid = _is_integral(value)
    elif dtype is bool:
        valid = isinstance(value, _BOOL)
    else:
        valid = isinstance(value, dtype)
    if not valid or _is_missing(value):
        raise ValueError(f"{label}: expected {dtype.__name__}, got {value!r}")
