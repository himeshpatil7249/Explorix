"""Tests for Explorix 1.0 selection validation in core.validator."""

from __future__ import annotations

import pandas as pd
import pytest

from explorix import (
    AmbiguousColumnError,
    ColumnNotFoundError,
    ConfigurationError,
    EmptyDataError,
    InvalidDataError,
)
from explorix.core.validator import (
    build_column_refs,
    is_series_hashable,
    validate_selection,
)


def test_validate_selection_supports_one_or_two_columns_and_single_string_type() -> None:
    df = pd.DataFrame(
        {
            "department": ["Sales", "Engineering", "HR"],
            "salary": [60000, 95000, 55000],
            "age": [29, 34, 41],
        }
    )
    snapshot = df.copy(deep=True)

    single_tuple = validate_selection(df, ("salary",), types=("numerical",))
    assert len(single_tuple.selected_columns) == 1
    assert single_tuple.selected_columns[0].ref.display_name == "salary"
    assert single_tuple.selected_columns[0].declared_type == "numerical"

    single_str = validate_selection(df, ("salary",), types="  NUMERICAL ")
    assert single_str.selected_columns[0].declared_type == "numerical"

    pair = validate_selection(
        df,
        ("department", "salary"),
        types=("categorical", "numerical"),
    )
    assert len(pair.selected_columns) == 2
    assert pair.selected_columns[0].declared_type == "categorical"
    assert pair.selected_columns[1].declared_type == "numerical"

    pd.testing.assert_frame_equal(df, snapshot)


def test_validate_selection_handles_non_string_and_duplicate_columns() -> None:
    df = pd.DataFrame(
        [[1, 2, "a", 10.0]],
        columns=["dup", "dup", 0, ("group", "metric")],
    )

    # Selecting unique non-string columns works even when unrelated duplicate columns exist
    res = validate_selection(df, (0, ("group", "metric")), types=("categorical", "numerical"))
    assert res.has_duplicate_column_names is True
    assert res.selected_columns[0].ref.position == 2
    assert res.selected_columns[1].ref.position == 3

    # Selecting the duplicated label must raise AmbiguousColumnError
    with pytest.raises(AmbiguousColumnError):
        validate_selection(df, ("dup",), types="numerical")

    # Bool False must not match integer column 0
    with pytest.raises(ColumnNotFoundError):
        validate_selection(df, (False,), types="categorical")


@pytest.mark.parametrize(
    ("bad_df", "expected_exc"),
    [
        (None, InvalidDataError),
        ([1, 2, 3], InvalidDataError),
        ({"a": [1, 2]}, InvalidDataError),
        (pd.DataFrame(), EmptyDataError),
        (pd.DataFrame(columns=["a", "b"]), EmptyDataError),
    ],
)
def test_validate_selection_rejects_invalid_or_empty_dataframes(
    bad_df: object,
    expected_exc: type[Exception],
) -> None:
    with pytest.raises(expected_exc):
        validate_selection(bad_df, ("a",), types="numerical")


def test_validate_selection_rejects_bad_column_and_type_combinations() -> None:
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]})

    # 0 or 3+ columns
    with pytest.raises(ConfigurationError):
        validate_selection(df, (), types=())
    with pytest.raises(ConfigurationError):
        validate_selection(df, ("a", "b", "c"), types=("numerical", "numerical", "numerical"))

    # Bare string for columns sequence
    with pytest.raises(ConfigurationError):
        validate_selection(df, "a", types="numerical")  # type: ignore[arg-type]

    # Mismatched counts (including single string type for 2 columns)
    with pytest.raises(ConfigurationError):
        validate_selection(df, ("a", "b"), types="numerical")
    with pytest.raises(ConfigurationError):
        validate_selection(df, ("a",), types=("numerical", "categorical"))

    # Unsupported types & non-string types
    with pytest.raises(ConfigurationError):
        validate_selection(df, ("a",), types="datetime")
    with pytest.raises(ConfigurationError):
        validate_selection(df, ("a",), types=(123,))  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError):
        validate_selection(df, ("a",), types=123)  # type: ignore[arg-type]

    # Missing column
    with pytest.raises(ColumnNotFoundError):
        validate_selection(df, ("missing",), types="numerical")

    # Selecting the same column twice
    with pytest.raises(ConfigurationError):
        validate_selection(df, ("a", "a"), types=("numerical", "numerical"))


def test_build_column_refs_and_is_series_hashable() -> None:
    df = pd.DataFrame([[1, 2, 3]], columns=["dup", "dup", ("nested", 0)])
    refs = build_column_refs(df)
    assert [ref.internal_id for ref in refs] == ["col_0", "col_1", "col_2"]
    assert [ref.display_name for ref in refs] == ["dup", "dup", "('nested', 0)"]

    assert is_series_hashable(pd.Series(["a", "b", None])) is True
    assert is_series_hashable(pd.Series([1, 2, 3], dtype="Int64")) is True
    assert is_series_hashable(pd.Series([[1, 2], [3]], dtype=object)) is False
    assert is_series_hashable(pd.Series([{"a": 1}, None], dtype=object)) is False
