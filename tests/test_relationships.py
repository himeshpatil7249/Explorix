"""Tests for explorix.plotting.relationships."""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from explorix import ConfigurationError
from explorix.core.plot_selector import PlotPlan, select_plots
from explorix.core.validator import validate_selection
from explorix.plotting.relationships import plot_regression, plot_relationships
from explorix.plotting.styles import close_figures


def test_relationships_numerical_numerical_scatter_and_regression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_show() -> None:
        raise AssertionError("Plotting functions must not call plt.show().")

    monkeypatch.setattr(plt, "show", _forbid_show)

    rng = np.random.default_rng(10)
    x = rng.normal(35.0, 8.0, size=50)
    y = 2_000.0 * x + rng.normal(0.0, 4_000.0, size=50)
    df = pd.DataFrame(
        {
            "age": pd.Series([*x[:-1], np.inf], dtype="Float64"),
            "salary": pd.Series([*y[:-1], pd.NA], dtype="Float64"),
        }
    )
    snapshot = df.copy(deep=True)

    plan = select_plots(validate_selection(df, ("age", "salary"), types=("numerical", "numerical")))
    assert plan.plot_kinds == ("scatter", "regression")

    figs = plot_relationships(df, plan)
    try:
        assert len(figs) == 2
        titles = [fig.axes[0].get_title() for fig in figs]
        assert "Scatter Plot" in titles[0]
        assert "Regression Fit" in titles[1]
        assert len(plt.get_fignums()) == 2
    finally:
        close_figures(figs)

    assert plt.get_fignums() == []
    pd.testing.assert_frame_equal(df, snapshot)


def test_relationships_num_num_safeguards_and_large_dataset_sampling() -> None:
    rng = np.random.default_rng(99)
    large_df = pd.DataFrame(
        {
            "x": rng.normal(0, 1, size=400),
            "y": rng.normal(0, 1, size=400),
            "tiny_x": [1.0, 2.0] + [np.nan] * 398,
            "tiny_y": [3.0, 5.0] + [np.nan] * 398,
            "const": [5.0] * 400,
        }
    )

    # Deterministic sampling reduces plotted point count cleanly
    plan_large = select_plots(
        validate_selection(large_df, ("x", "y"), types=("numerical", "numerical"))
    )
    figs_a = plot_relationships(large_df, plan_large, sample_size=80)
    figs_b = plot_relationships(large_df, plan_large, sample_size=80)
    try:
        offsets_a = figs_a[0].axes[0].collections[0].get_offsets()
        offsets_b = figs_b[0].axes[0].collections[0].get_offsets()
        assert len(offsets_a) == 80
        np.testing.assert_array_equal(offsets_a, offsets_b)
    finally:
        close_figures([*figs_a, *figs_b])

    # 2 paired rows -> scatter only, regression skipped
    tiny_plan = select_plots(
        validate_selection(large_df, ("tiny_x", "tiny_y"), types=("numerical", "numerical"))
    )
    tiny_figs = plot_relationships(large_df, tiny_plan)
    try:
        assert len(tiny_figs) == 1
        assert "Scatter Plot" in tiny_figs[0].axes[0].get_title()
    finally:
        close_figures(tiny_figs)

    assert (
        plot_regression(np.array([1.0, 2.0]), np.array([3.0, 4.0]), xlabel="x", ylabel="y") is None
    )

    # Constant column yields zero figures
    const_plan = select_plots(
        validate_selection(large_df, ("x", "const"), types=("numerical", "numerical"))
    )
    assert plot_relationships(large_df, const_plan) == []
    assert plt.get_fignums() == []


def test_relationships_num_cat_supports_both_column_orders_and_safeguards() -> None:
    df = pd.DataFrame(
        {
            "department": ["Eng", "Eng", "Eng", "Sales", "Sales", "Sales", "HR", "HR", "HR"],
            "salary": pd.Series(
                [110.0, 120.0, 130.0, 75.0, 85.0, 95.0, 65.0, 70.0, pd.NA],
                dtype="Float64",
            ),
            "small_cat": ["A", "B", "A", "B", None, None, None, None, None],
            "small_num": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0],
        }
    )
    snapshot = df.copy(deep=True)

    # Order 1: ("categorical", "numerical")
    plan_cat_first = select_plots(
        validate_selection(df, ("department", "salary"), types=("categorical", "numerical"))
    )
    # Order 2: ("numerical", "categorical")
    plan_num_first = select_plots(
        validate_selection(df, ("salary", "department"), types=("numerical", "categorical"))
    )

    figs_1 = plot_relationships(df, plan_cat_first)
    figs_2 = plot_relationships(df, plan_num_first)
    try:
        assert len(figs_1) == len(figs_2) == 3
        assert [f.axes[0].get_title() for f in figs_1] == [f.axes[0].get_title() for f in figs_2]
        assert "Box Plot" in figs_1[0].axes[0].get_title()
        assert "Violin Plot" in figs_1[1].axes[0].get_title()
        assert "Summary Bar Plot" in figs_1[2].axes[0].get_title()
    finally:
        close_figures([*figs_1, *figs_2])

    # Small sample skips Violin -> Box + Summary Bar
    small_plan = select_plots(
        validate_selection(df, ("small_num", "small_cat"), types=("numerical", "categorical"))
    )
    small_figs = plot_relationships(df, small_plan)
    try:
        assert len(small_figs) == 2
        titles = [f.axes[0].get_title() for f in small_figs]
        assert all("Violin" not in t for t in titles)
    finally:
        close_figures(small_figs)

    assert plt.get_fignums() == []
    pd.testing.assert_frame_equal(df, snapshot)


def test_relationships_num_cat_caps_high_cardinality_and_handles_type_collisions() -> None:
    n = 100
    df = pd.DataFrame(
        {
            "city": [f"City_{i % 25}" for i in range(n)],
            "score": np.linspace(10.0, 99.0, n),
            "mixed_cat": pd.Series(([1, "1", 2, "2"] * 25), dtype=object),
        }
    )

    high_plan = select_plots(
        validate_selection(df, ("city", "score"), types=("categorical", "numerical"))
    )
    high_figs = plot_relationships(df, high_plan)
    try:
        assert len(high_figs) == 3
        # Horizontal groups capped at 12
        assert len(high_figs[0].axes[0].get_yticklabels()) == 12
    finally:
        close_figures(high_figs)

    mixed_plan = select_plots(
        validate_selection(df, ("mixed_cat", "score"), types=("categorical", "numerical"))
    )
    mixed_figs = plot_relationships(df, mixed_plan)
    try:
        assert len(mixed_figs) == 3
        labels = [t.get_text() for t in mixed_figs[0].axes[0].get_xticklabels()]
        assert "1 (int)" in labels
        assert "1 (str)" in labels
    finally:
        close_figures(mixed_figs)

    assert plt.get_fignums() == []


def test_relationships_categorical_categorical_grouped_and_stacked_bars() -> None:
    n = 90
    df = pd.DataFrame(
        {
            "region": ["North", "South", "East"] * 30,
            "tier": ["Gold", "Silver", "Bronze"] * 30,
            "many_left": [f"L_{i % 18}" for i in range(n)],
            "many_right": [f"R_{i % 10}" for i in range(n)],
            "const_cat": ["Only"] * n,
        }
    )
    snapshot = df.copy(deep=True)

    plan = select_plots(
        validate_selection(df, ("region", "tier"), types=("categorical", "categorical"))
    )
    assert plan.plot_kinds == ("grouped_bar", "stacked_bar")

    figs = plot_relationships(df, plan)
    try:
        assert len(figs) == 2
        assert "Grouped Count Bar Plot" in figs[0].axes[0].get_title()
        assert "100% Stacked Bar Plot" in figs[1].axes[0].get_title()
        assert figs[1].axes[0].get_ylim() == (0.0, 100.0)
    finally:
        close_figures(figs)

    # High-cardinality Cat+Cat caps primary at 10 + Other and secondary at 6 + Other
    high_plan = select_plots(
        validate_selection(df, ("many_left", "many_right"), types=("categorical", "categorical"))
    )
    high_figs = plot_relationships(df, high_plan)
    try:
        assert len(high_figs) == 2
        y_labels = [t.get_text() for t in high_figs[0].axes[0].get_yticklabels()]
        assert len(y_labels) == 11
        assert "Other" in y_labels
        legend_labels = [t.get_text() for t in high_figs[0].axes[0].get_legend().get_texts()]
        assert len(legend_labels) == 7
        assert "Other" in legend_labels
    finally:
        close_figures(high_figs)

    # Constant category yields zero plots
    const_plan = select_plots(
        validate_selection(df, ("region", "const_cat"), types=("categorical", "categorical"))
    )
    assert plot_relationships(df, const_plan) == []

    assert plt.get_fignums() == []
    pd.testing.assert_frame_equal(df, snapshot)


def test_relationships_invalid_plans_raise_and_clean_up_figures() -> None:
    df = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "b": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
            "c": ["X", "X", "X", "Y", "Y", "Y"],
            "d": ["P", "Q", "P", "Q", "P", "Q"],
        }
    )

    single_sel = validate_selection(df, ("a",), types="numerical")
    with pytest.raises(ConfigurationError):
        plot_relationships(
            df,
            PlotPlan(
                combination="single_numerical",
                columns=single_sel.selected_columns,
                plot_kinds=(),
            ),
        )

    num_sel = validate_selection(df, ("a", "b"), types=("numerical", "numerical"))
    with pytest.raises(ConfigurationError):
        plot_relationships(
            df,
            PlotPlan(
                combination="numerical_numerical",
                columns=num_sel.selected_columns,
                plot_kinds=("scatter", "bad_kind"),
            ),
        )
    assert plt.get_fignums() == []

    num_cat_sel = validate_selection(df, ("a", "c"), types=("numerical", "categorical"))
    with pytest.raises(ConfigurationError):
        plot_relationships(
            df,
            PlotPlan(
                combination="numerical_categorical",
                columns=num_cat_sel.selected_columns,
                plot_kinds=("box", "bad_kind"),
            ),
        )
    assert plt.get_fignums() == []

    cat_sel = validate_selection(df, ("c", "d"), types=("categorical", "categorical"))
    with pytest.raises(ConfigurationError):
        plot_relationships(
            df,
            PlotPlan(
                combination="categorical_categorical",
                columns=cat_sel.selected_columns,
                plot_kinds=("grouped_bar", "bad_kind"),
            ),
        )
    assert plt.get_fignums() == []


def test_grouped_bar_uses_integer_count_ticks_without_warnings() -> None:
    df = pd.DataFrame(
        {
            "dept": ["Eng", "Eng", "Sales", "Sales", "HR", "Marketing"],
            "level": ["Mid", "Senior", "Junior", "Mid", "Junior", "Senior"],
            "long_cat": ["Alpha_Long_Group", "Beta_Long_Group"] * 3,
        }
    )

    # Vertical grouped bar (max count = 1, short labels)
    vert_plan = select_plots(
        validate_selection(df, ("dept", "level"), types=("categorical", "categorical"))
    )
    # Horizontal grouped bar (long labels)
    horiz_plan = select_plots(
        validate_selection(df, ("long_cat", "level"), types=("categorical", "categorical"))
    )

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        vert_figs = plot_relationships(df, vert_plan)
        horiz_figs = plot_relationships(df, horiz_plan)
        try:
            vert_figs[0].canvas.draw()
            horiz_figs[0].canvas.draw()
            assert all(float(t).is_integer() for t in vert_figs[0].axes[0].get_yticks())
            assert all(float(t).is_integer() for t in horiz_figs[0].axes[0].get_xticks())
        finally:
            close_figures([*vert_figs, *horiz_figs])

    assert recorded == []
    assert plt.get_fignums() == []
