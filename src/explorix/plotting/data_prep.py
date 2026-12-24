"""Shared, non-destructive Pandas/NumPy preparation helpers for plotting."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from explorix.utils.formatting import safe_display_name, truncate_label


def extract_finite_numeric_values(series: pd.Series) -> tuple[np.ndarray, int, int]:
    """Extract finite float64 values from a numeric or coercible Series.

    Never modifies the input Series.

    Returns
    -------
    tuple[np.ndarray, int, int]
        ``(finite_values, infinite_count, coerced_failures)``.
    """
    non_null = series.dropna()
    if non_null.empty:
        return np.empty(0, dtype=np.float64), 0, 0

    coerced_failures = 0
    if pd.api.types.is_numeric_dtype(non_null.dtype) and not pd.api.types.is_bool_dtype(
        non_null.dtype
    ):
        arr = non_null.to_numpy(dtype=np.float64, copy=False)
    else:
        coerced = pd.to_numeric(non_null, errors="coerce")
        coerced_failures = int(coerced.isna().sum())
        valid = coerced.dropna()
        if valid.empty:
            return np.empty(0, dtype=np.float64), 0, coerced_failures
        arr = valid.to_numpy(dtype=np.float64, copy=False)

    non_nan = arr[~np.isnan(arr)]
    is_inf = np.isinf(non_nan)
    infinite_count = int(np.sum(is_inf))
    finite = non_nan[~is_inf]
    return finite, infinite_count, coerced_failures


def extract_paired_finite_numeric(
    series_a: pd.Series,
    series_b: pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Return row-aligned finite float64 arrays where both Series are valid numbers."""
    paired = pd.concat([series_a, series_b], axis=1)
    left_num = pd.to_numeric(paired.iloc[:, 0], errors="coerce")
    right_num = pd.to_numeric(paired.iloc[:, 1], errors="coerce")

    left_arr = left_num.to_numpy(dtype=np.float64, copy=False)
    right_arr = right_num.to_numpy(dtype=np.float64, copy=False)
    valid_mask = np.isfinite(left_arr) & np.isfinite(right_arr)
    return left_arr[valid_mask], right_arr[valid_mask]


def extract_paired_numeric_categorical(
    num_series: pd.Series,
    cat_series: pd.Series,
) -> tuple[np.ndarray, pd.Series]:
    """Return row-aligned finite numbers and non-null categories."""
    num_coerced = pd.to_numeric(num_series, errors="coerce")
    num_arr = num_coerced.to_numpy(dtype=np.float64, copy=False)
    cat_valid = cat_series.notna().to_numpy(dtype=bool, copy=False)
    valid_mask = np.isfinite(num_arr) & cat_valid
    return num_arr[valid_mask], cat_series.iloc[valid_mask]


def extract_non_null_value_counts(series: pd.Series) -> tuple[pd.Series, bool]:
    """Compute positive non-null category counts without modifying the input Series.

    Unused categories with count == 0 in pandas ``Categorical`` columns are excluded.
    Falls back to string representations if an object type raises ``TypeError``.
    """
    non_null = series.dropna()
    if non_null.empty:
        return pd.Series(dtype="int64"), False

    try:
        vc = non_null.value_counts(dropna=True)
        used_fallback = False
    except TypeError:
        normalized = pd.Series([repr(v) for v in non_null.tolist()], dtype="string")
        vc = normalized.value_counts(dropna=True)
        used_fallback = True

    if not vc.empty:
        vc = vc[vc > 0]
    return vc, used_fallback


def disambiguate_category_labels(
    items: list[tuple[Any, int]],
) -> tuple[list[tuple[str, str, int]], bool]:
    """Convert raw category keys into unique display labels, tagging type collisions."""
    base_labels = [safe_display_name(raw_val) for raw_val, _ in items]
    counts_by_label: dict[str, int] = {}
    for label in base_labels:
        counts_by_label[label] = counts_by_label.get(label, 0) + 1

    had_collision = any(count > 1 for count in counts_by_label.values())
    seen_final: set[str] = set()
    resolved: list[tuple[str, str, int]] = []

    for (raw_val, freq), base_label in zip(items, base_labels, strict=True):
        raw_type = type(raw_val).__name__
        candidate = f"{base_label} ({raw_type})" if counts_by_label[base_label] > 1 else base_label
        if candidate in seen_final:
            suffix = 1
            dedup = f"{candidate} #{suffix}"
            while dedup in seen_final:
                suffix += 1
                dedup = f"{candidate} #{suffix}"
            candidate = dedup
        seen_final.add(candidate)
        resolved.append((candidate, raw_type, freq))

    return resolved, had_collision


def _safe_key(value: Any) -> tuple[type[Any], Any]:
    candidate = (type(value), value)
    try:
        hash(candidate)
        return candidate
    except TypeError:
        return (type(value), repr(value))


def truncate_unique_labels(
    labels: Sequence[str],
    *,
    max_length: int,
) -> tuple[list[str], set[str]]:
    """Truncate category labels while keeping every label distinct."""
    used: set[str] = set()
    result: list[str] = []

    for label in labels:
        short = truncate_label(label, max_length)
        if short in used:
            suffix = 1
            while True:
                tag = f"#{suffix}"
                prefix_limit = max(1, max_length - len(tag))
                candidate = f"{truncate_label(short, prefix_limit)}{tag}"
                if candidate not in used:
                    short = candidate
                    break
                suffix += 1
        used.add(short)
        result.append(short)

    return result, used


def map_series_to_top_categories(
    series: pd.Series,
    *,
    max_categories: int,
    include_other: bool = False,
    max_label_len: int = 24,
) -> tuple[pd.Series, list[str]]:
    """Map a categorical Series onto top-K clean string labels (plus optional Other).

    Returns ``(mapped_series, ordered_labels)`` without modifying ``series``.
    """
    vc, used_fallback = extract_non_null_value_counts(series)
    if vc.empty:
        return pd.Series([None] * len(series), index=series.index, dtype=object), []

    unique_count = int(vc.size)
    if unique_count <= 5_000:
        raw_items = [(idx, int(cnt)) for idx, cnt in vc.items()]
        labeled_all, _ = disambiguate_category_labels(raw_items)
        paired = list(zip(raw_items, labeled_all, strict=True))
        paired.sort(key=lambda pair: (-pair[1][2], pair[1][0], pair[1][1]))
        top_pairs = paired[:max_categories]
        has_tail = len(paired) > max_categories
    else:
        raw_top = [(idx, int(cnt)) for idx, cnt in vc.iloc[:max_categories].items()]
        labeled_top, _ = disambiguate_category_labels(raw_top)
        paired = list(zip(raw_top, labeled_top, strict=True))
        paired.sort(key=lambda pair: (-pair[1][2], pair[1][0], pair[1][1]))
        top_pairs = paired
        has_tail = unique_count > max_categories

    disambig_list = [disambig_label for _, (disambig_label, _, _) in top_pairs]
    short_labels, used_labels = truncate_unique_labels(disambig_list, max_length=max_label_len)
    ordered_labels = list(short_labels)
    label_by_key = {
        _safe_key(raw_val): short
        for ((raw_val, _), _), short in zip(top_pairs, short_labels, strict=True)
    }

    other_label: str | None = None
    if include_other and has_tail:
        candidate = "Other"
        while candidate in used_labels:
            candidate = f"{candidate}*"
        other_label = candidate
        ordered_labels.append(other_label)

    if used_fallback:
        mapped_vals = [
            None if pd.isna(v) else label_by_key.get(_safe_key(repr(v)), other_label)
            for v in series.tolist()
        ]
    else:
        mapped_vals = [
            None
            if (v is None or v is pd.NA or (pd.api.types.is_scalar(v) and bool(pd.isna(v))))
            else label_by_key.get(_safe_key(v), other_label)
            for v in series.tolist()
        ]

    mapped_series = pd.Series(mapped_vals, index=series.index, dtype=object)
    return mapped_series, ordered_labels


def sample_dataframe(
    df: pd.DataFrame,
    *,
    sample_size: int | None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, bool]:
    """Return a deterministic row-ordered sample without modifying the input DataFrame."""
    n_rows = df.shape[0]
    if sample_size is None or n_rows <= sample_size:
        return df, False
    if sample_size <= 0:
        raise ValueError(f"sample_size must be a positive integer, got {sample_size!r}.")

    rng = np.random.default_rng(random_state)
    selected_positions = np.sort(rng.choice(n_rows, size=sample_size, replace=False))
    return df.iloc[selected_positions], True
