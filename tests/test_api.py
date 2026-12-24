"""End-to-end integration tests for the public explorix.visualize() API."""

from __future__ import annotations

import runpy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import explorix
from explorix import (
    AmbiguousColumnError,
    ColumnNotFoundError,
    ConfigurationError,
    EmptyDataError,
    InvalidDataError,
)


def _sample_hr_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "department": [
                "Engineering",
                "Engineering",
                "Engineering",
                "Engineering",
                "Sales",
                "Sales",
                "Sales",
                "Sales",
                "HR",
                "HR",
                "HR",
                "HR",
            ],
            "tier": [
                "Senior",
                "Senior",
                "Mid",
                "Junior",
                "Senior",
                "Mid",
                "Mid",
                "Junior",
                "Senior",
                "Mid",
                "Junior",
                "Junior",
            ],
            "age": [35, 42, 29, 24, 38, 31, 28, 23, 45, 33, 27, 25],
            "salary": [
                135_000,
                150_000,
                110_000,
                85_000,
                95_000,
                78_000,
                72_000,
                60_000,
                92_000,
                74_000,
                62_000,
                58_000,
            ],
            "const_col": [100] * 12,
        }
    )


def test_visualize_all_five_combinations_display_once_and_preserve_dataframe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_calls: list[list[str]] = []

    def _capture_show() -> None:
        titles = [plt.figure(num).axes[0].get_title() for num in plt.get_fignums()]
        recorded_calls.append(titles)

    monkeypatch.setattr(plt, "show", _capture_show)

    df = _sample_hr_dataframe()
    snapshot = df.copy(deep=True)

    # 1. Single numerical (single string shorthand & tuple)
    assert explorix.visualize(df, "salary", types="numerical") is None
    assert len(recorded_calls[-1]) == 3
    assert any("Histogram" in t for t in recorded_calls[-1])
    assert any("KDE" in t for t in recorded_calls[-1])
    assert any("Box Plot" in t for t in recorded_calls[-1])
    assert plt.get_fignums() == []

    explorix.visualize(df, "salary", types=("numerical",))
    assert len(recorded_calls[-1]) == 3
    assert plt.get_fignums() == []

    # 2. Single categorical
    explorix.visualize(df, "department", types="categorical")
    assert len(recorded_calls[-1]) == 2
    assert any("Category Counts" in t for t in recorded_calls[-1])
    assert any("Share Breakdown" in t for t in recorded_calls[-1])
    assert plt.get_fignums() == []

    # 3. Numerical + Numerical (no single-column distributions)
    explorix.visualize(df, "age", "salary", types=("numerical", "numerical"))
    assert len(recorded_calls[-1]) == 2
    assert any("Scatter Plot" in t for t in recorded_calls[-1])
    assert any("Regression Fit" in t for t in recorded_calls[-1])
    assert all("Histogram" not in t for t in recorded_calls[-1])
    assert plt.get_fignums() == []

    # 4. Numerical + Categorical (both orders produce identical charts)
    explorix.visualize(df, "department", "salary", types=("categorical", "numerical"))
    titles_cat_first = recorded_calls[-1]
    assert len(titles_cat_first) == 3
    assert plt.get_fignums() == []

    explorix.visualize(df, "salary", "department", types=("numerical", "categorical"))
    titles_num_first = recorded_calls[-1]
    assert titles_cat_first == titles_num_first
    assert plt.get_fignums() == []

    # 5. Categorical + Categorical
    explorix.visualize(df, "department", "tier", types=("categorical", "categorical"))
    assert len(recorded_calls[-1]) == 2
    assert any("Grouped Count Bar Plot" in t for t in recorded_calls[-1])
    assert any("100% Stacked Bar Plot" in t for t in recorded_calls[-1])
    assert plt.get_fignums() == []

    # Exactly 7 calls to plt.show() across the 7 visualize() calls above (1 per call)
    assert len(recorded_calls) == 7
    pd.testing.assert_frame_equal(df, snapshot)


def test_visualize_skips_unsuitable_data_without_calling_show(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    show_calls = 0

    def _count_show() -> None:
        nonlocal show_calls
        show_calls += 1

    monkeypatch.setattr(plt, "show", _count_show)

    df = _sample_hr_dataframe()
    explorix.visualize(df, "const_col", types="numerical")
    assert show_calls == 0
    assert plt.get_fignums() == []


def test_visualize_handles_messy_nullable_non_string_columns_and_show_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = pd.DataFrame(
        [
            [10, "A", np.inf],
            [20, "B", 2.0],
            [30, "A", 3.0],
            [40, "B", 4.0],
            [50, "A", 5.0],
            [pd.NA, None, 6.0],
        ],
        columns=[0, ("group", "label"), "metric"],
    )
    df[0] = df[0].astype("Int64")
    snapshot = df.copy(deep=True)

    show_calls = 0

    def _ok_show() -> None:
        nonlocal show_calls
        show_calls += 1

    monkeypatch.setattr(plt, "show", _ok_show)
    explorix.visualize(df, ("group", "label"), 0, types=("categorical", "numerical"))
    assert show_calls == 1
    assert plt.get_fignums() == []
    pd.testing.assert_frame_equal(df, snapshot)

    def _broken_show() -> None:
        raise RuntimeError("backend crashed")

    monkeypatch.setattr(plt, "show", _broken_show)
    with pytest.raises(RuntimeError, match="backend crashed"):
        explorix.visualize(df, "metric", types="numerical")
    assert plt.get_fignums() == []


def test_visualize_raises_clear_errors_for_invalid_inputs() -> None:
    df = _sample_hr_dataframe()
    dup_df = pd.concat([df[["salary"]], df[["salary"]]], axis=1)

    with pytest.raises(InvalidDataError):
        explorix.visualize("not_a_dataframe", "salary", types="numerical")  # type: ignore[arg-type]

    with pytest.raises(EmptyDataError):
        explorix.visualize(pd.DataFrame(), "salary", types="numerical")

    with pytest.raises(ColumnNotFoundError):
        explorix.visualize(df, "does_not_exist", types="numerical")

    with pytest.raises(AmbiguousColumnError):
        explorix.visualize(dup_df, "salary", types="numerical")

    with pytest.raises(ConfigurationError):
        explorix.visualize(df, types=())

    with pytest.raises(ConfigurationError):
        explorix.visualize(
            df, "department", "age", "salary", types=("categorical", "numerical", "numerical")
        )

    with pytest.raises(ConfigurationError):
        explorix.visualize(df, "department", "salary", types=("categorical",))

    with pytest.raises(ConfigurationError):
        explorix.visualize(df, "salary", types="datetime")

    with pytest.raises(TypeError):
        explorix.visualize(df, "salary")  # type: ignore[call-arg]

    assert plt.get_fignums() == []


def test_quickstart_example_executes_all_five_combinations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    show_calls = 0

    def _count_show() -> None:
        nonlocal show_calls
        show_calls += 1

    monkeypatch.setattr(plt, "show", _count_show)
    quickstart_path = Path(__file__).resolve().parents[1] / "examples" / "quickstart.py"
    runpy.run_path(str(quickstart_path), run_name="__main__")

    assert show_calls == 5
    assert plt.get_fignums() == []
