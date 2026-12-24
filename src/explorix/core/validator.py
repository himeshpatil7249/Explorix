"""Structural DataFrame, column selection, and type validation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd

from explorix.exceptions import (
    AmbiguousColumnError,
    ColumnNotFoundError,
    ConfigurationError,
    EmptyDataError,
    InvalidDataError,
)
from explorix.utils.formatting import safe_display_name

SUPPORTED_COLUMN_TYPES: frozenset[str] = frozenset({"numerical", "categorical"})


@dataclass(frozen=True, slots=True)
class ColumnRef:
    """Stable column reference handling duplicate and non-string labels."""

    position: int
    name: Any
    display_name: str
    internal_id: str


@dataclass(frozen=True, slots=True)
class SelectedColumn:
    """A validated DataFrame column together with its user-declared plotting type."""

    ref: ColumnRef
    declared_type: Literal["numerical", "categorical"]


@dataclass(frozen=True, slots=True)
class SelectionResult:
    """Validated DataFrame and 1-or-2 column selection ready for plot selection."""

    df: pd.DataFrame
    selected_columns: tuple[SelectedColumn, ...]
    has_duplicate_column_names: bool


def is_series_hashable(series: pd.Series) -> bool:
    """Return True if all non-null values in a Series are hashable."""
    if series.dtype != object and not isinstance(series.dtype, pd.CategoricalDtype):
        return True
    try:
        series.nunique(dropna=True)
    except TypeError:
        return False
    return True


def _labels_equal(left: Any, right: Any) -> bool:
    """Compare column labels without treating bool as equal to int (True == 1)."""
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return False


def _find_duplicate_labels(column_refs: tuple[ColumnRef, ...]) -> tuple[bool, tuple[str, ...]]:
    counts: dict[Any, list[ColumnRef]] = {}
    fallback_counts: dict[str, list[ColumnRef]] = {}
    for ref in column_refs:
        try:
            key = (type(ref.name), ref.name) if isinstance(ref.name, (bool, int)) else ref.name
            hash(key)
            counts.setdefault(key, []).append(ref)
        except TypeError:
            fallback_counts.setdefault(ref.display_name, []).append(ref)

    duplicates: list[str] = []
    for refs in counts.values():
        if len(refs) > 1:
            duplicates.append(refs[0].display_name)
    for display_name, refs in fallback_counts.items():
        if len(refs) > 1 and display_name not in duplicates:
            duplicates.append(display_name)
    return bool(duplicates), tuple(duplicates)


def build_column_refs(df: pd.DataFrame) -> tuple[ColumnRef, ...]:
    """Build stable positional ColumnRef entries preserving duplicate and non-string labels."""
    refs: list[ColumnRef] = []
    for position in range(df.shape[1]):
        name = df.columns[position]
        refs.append(
            ColumnRef(
                position=position,
                name=name,
                display_name=safe_display_name(name),
                internal_id=f"col_{position}",
            )
        )
    return tuple(refs)


def _normalize_selection_types(
    types: Sequence[str] | str,
    n_columns: int,
) -> tuple[Literal["numerical", "categorical"], ...]:
    if isinstance(types, str):
        raw_types: tuple[Any, ...] = (types,)
    elif isinstance(types, Sequence) and not isinstance(types, (bytes, bytearray)):
        raw_types = tuple(types)
    else:
        raise ConfigurationError(
            "types must be a column type string (for 1 column) or a sequence of types "
            f"matching the selected columns, got {type(types).__name__}."
        )

    if len(raw_types) != n_columns:
        raise ConfigurationError(
            f"Number of types ({len(raw_types)}) must match number of selected columns "
            f"({n_columns})."
        )

    normalized: list[Literal["numerical", "categorical"]] = []
    for raw_type in raw_types:
        if not isinstance(raw_type, str):
            raise ConfigurationError(
                f"Each column type must be a string, got {type(raw_type).__name__}."
            )
        lowered = raw_type.strip().lower()
        if lowered not in SUPPORTED_COLUMN_TYPES:
            allowed = ", ".join(sorted(SUPPORTED_COLUMN_TYPES))
            raise ConfigurationError(
                f"Unsupported column type {raw_type!r}; Explorix 1.0 supports: {allowed}."
            )
        normalized.append(lowered)  # type: ignore[arg-type]

    return tuple(normalized)


def validate_selection(
    df: Any,
    columns: Sequence[Any],
    types: Sequence[str] | str,
) -> SelectionResult:
    """Validate DataFrame, 1 or 2 selected column names, and matching column types.

    Preserves the original DataFrame without copying or mutating it, and rejects
    ambiguous duplicate column labels cleanly.
    """
    if not isinstance(df, pd.DataFrame):
        raise InvalidDataError(f"Explorix requires a pandas.DataFrame, got {type(df).__name__}.")
    if df.shape[1] == 0:
        raise EmptyDataError("Input DataFrame contains zero columns.")
    if df.shape[0] == 0:
        raise EmptyDataError("Input DataFrame contains zero rows.")

    if isinstance(columns, (str, bytes, bytearray)) or not isinstance(columns, Sequence):
        raise ConfigurationError(
            f"columns must be a sequence of 1 or 2 column names, got {type(columns).__name__}."
        )
    if len(columns) == 0:
        raise ConfigurationError(
            "At least 1 column must be selected (Explorix 1.0 supports 1 or 2 columns)."
        )
    if len(columns) > 2:
        raise ConfigurationError(
            f"Explorix 1.0 supports 1 or 2 columns at a time, got {len(columns)}."
        )

    normalized_types = _normalize_selection_types(types, len(columns))
    column_refs = build_column_refs(df)
    has_duplicates, _ = _find_duplicate_labels(column_refs)

    selected: list[SelectedColumn] = []
    seen_positions: set[int] = set()

    for col_key, declared_type in zip(columns, normalized_types, strict=True):
        matches = [ref for ref in column_refs if _labels_equal(ref.name, col_key)]
        if not matches:
            raise ColumnNotFoundError(f"Column {col_key!r} was not found in the DataFrame.")
        if len(matches) > 1:
            raise AmbiguousColumnError(
                f"Column {col_key!r} appears {len(matches)} times in the DataFrame and "
                "cannot be selected unambiguously by label."
            )
        matched_ref = matches[0]
        if matched_ref.position in seen_positions:
            raise ConfigurationError(
                f"Column {matched_ref.display_name!r} was selected more than once; "
                "please select two distinct columns."
            )
        seen_positions.add(matched_ref.position)
        selected.append(SelectedColumn(ref=matched_ref, declared_type=declared_type))

    return SelectionResult(
        df=df,
        selected_columns=tuple(selected),
        has_duplicate_column_names=has_duplicates,
    )
