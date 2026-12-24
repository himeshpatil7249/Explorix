"""Tests for explorix.plotting.data_prep."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from explorix.plotting.data_prep import (
    disambiguate_category_labels,
    extract_finite_numeric_values,
    extract_non_null_value_counts,
    sample_dataframe,
    truncate_unique_labels,
)


def test_extract_finite_numeric_values_handles_nullable_inf_and_dirty_strings() -> None:
    nullable = pd.Series([10, 20, pd.NA, 30], dtype="Int64")
    snapshot = nullable.copy(deep=True)
    finite, inf_count, coerced_fail = extract_finite_numeric_values(nullable)
    assert finite.tolist() == [10.0, 20.0, 30.0]
    assert inf_count == 0
    assert coerced_fail == 0
    pd.testing.assert_series_equal(nullable, snapshot)

    with_inf = pd.Series([1.5, np.inf, -np.inf, np.nan, 2.5], dtype="Float64")
    finite_inf, inf_count, coerced_fail = extract_finite_numeric_values(with_inf)
    assert finite_inf.tolist() == [1.5, 2.5]
    assert inf_count == 2
    assert coerced_fail == 0

    dirty_str = pd.Series(["12.5", "oops", None, "7.5"], dtype="string")
    finite_str, inf_count, coerced_fail = extract_finite_numeric_values(dirty_str)
    assert finite_str.tolist() == [12.5, 7.5]
    assert inf_count == 0
    assert coerced_fail == 1

    all_missing = pd.Series([None, np.nan], dtype="float64")
    empty_vals, inf_count, coerced_fail = extract_finite_numeric_values(all_missing)
    assert empty_vals.size == 0
    assert inf_count == 0
    assert coerced_fail == 0

    all_bad_str = pd.Series(["abc", "xyz"], dtype="string")
    bad_vals, inf_count, coerced_fail = extract_finite_numeric_values(all_bad_str)
    assert bad_vals.size == 0
    assert inf_count == 0
    assert coerced_fail == 2


def test_extract_non_null_value_counts_filters_unused_categories_and_handles_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cat = pd.Series(pd.Categorical(["a", "a", "b", None], categories=["a", "b", "unused"]))
    snapshot = cat.copy(deep=True)
    vc, used_fallback = extract_non_null_value_counts(cat)
    assert used_fallback is False
    assert vc.to_dict() == {"a": 2, "b": 1}
    assert "unused" not in vc.index
    pd.testing.assert_series_equal(cat, snapshot)

    empty = pd.Series([None, pd.NA], dtype="string")
    vc_empty, used_fallback = extract_non_null_value_counts(empty)
    assert vc_empty.empty
    assert used_fallback is False

    # Verify TypeError fallback path cleanly
    obj_series = pd.Series([[1, 2], [1, 2], [3]], dtype=object)
    orig_vc = pd.Series.value_counts
    call_count = 0

    def _fail_once(self: pd.Series, *args: object, **kwargs: object) -> pd.Series:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise TypeError("unhashable")
        return orig_vc(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pd.Series, "value_counts", _fail_once, raising=True)
    vc_fallback, used_fallback = extract_non_null_value_counts(obj_series)
    assert used_fallback is True
    assert vc_fallback.to_dict() == {"[1, 2]": 2, "[3]": 1}


def test_disambiguate_category_labels_handles_clean_and_colliding_types() -> None:
    clean_items = [("North", 10), ("South", 5)]
    resolved, had_collision = disambiguate_category_labels(clean_items)
    assert had_collision is False
    assert resolved == [("North", "str", 10), ("South", "str", 5)]

    colliding = [(1, 4), ("1", 3), ("1 (int)", 2)]
    resolved_col, had_collision = disambiguate_category_labels(colliding)
    assert had_collision is True
    labels = [entry[0] for entry in resolved_col]
    assert labels == ["1 (int)", "1 (str)", "1 (int) #1"]
    assert len(set(labels)) == 3


def test_truncate_unique_labels_deduplicates_long_shared_prefixes() -> None:
    raw = [f"Enterprise_Product_Suite_Category_{i:02d}" for i in range(15)]
    short, used = truncate_unique_labels(raw, max_length=26)
    assert len(short) == 15
    assert len(used) == 15
    assert all(len(label) <= 26 for label in short)


def test_sample_dataframe_is_deterministic_order_preserving_and_non_mutating() -> None:
    df = pd.DataFrame({"x": list(range(50)), "y": list(range(50, 100))})
    df.index = [f"dup_{i % 4}" for i in range(50)]
    snapshot = df.copy(deep=True)

    full, sampled = sample_dataframe(df, sample_size=100)
    assert sampled is False
    assert full is df

    first, sampled_a = sample_dataframe(df, sample_size=15, random_state=7)
    second, sampled_b = sample_dataframe(df, sample_size=15, random_state=7)
    assert sampled_a is True and sampled_b is True
    assert first.shape == (15, 2)
    assert first["x"].is_monotonic_increasing
    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(df, snapshot)

    with pytest.raises(ValueError):
        sample_dataframe(df, sample_size=0)
