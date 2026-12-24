"""Tests for explorix.plotting.categorical."""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from explorix import ConfigurationError
from explorix.core.plot_selector import PlotPlan, select_plots
from explorix.core.validator import validate_selection
from explorix.plotting.categorical import plot_categorical, plot_pie
from explorix.plotting.styles import close_figures


def test_plot_categorical_creates_count_and_pie_without_calling_show(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_show() -> None:
        raise AssertionError("Plotting functions must not call plt.show().")

    monkeypatch.setattr(plt, "show", _forbid_show)

    df = pd.DataFrame({"region": ["North", "South", "East", "North", "South", "North"]})
    snapshot = df.copy(deep=True)

    selection = validate_selection(df, ("region",), types="categorical")
    plan = select_plots(selection)
    assert plan.plot_kinds == ("count", "pie")

    figures = plot_categorical(df, plan)
    try:
        assert len(figures) == 2
        assert "Category Counts" in figures[0].axes[0].get_title()
        assert "Share Breakdown" in figures[1].axes[0].get_title()
        assert len(plt.get_fignums()) == 2
    finally:
        close_figures(figures)

    assert plt.get_fignums() == []
    pd.testing.assert_frame_equal(df, snapshot)


def test_plot_categorical_cardinality_tiers_constant_and_empty() -> None:
    n = 40
    df = pd.DataFrame(
        {
            "medium": [f"Group_{i % 8}" for i in range(n)],
            "high": [f"City_with_very_long_name_{i % 25}" for i in range(n)],
            "const": ["Only"] * n,
            "empty": [None] * n,
        }
    )

    med_plan = select_plots(validate_selection(df, ("medium",), types="categorical"))
    assert med_plan.plot_kinds == ("count",)
    med_figs = plot_categorical(df, med_plan)
    try:
        assert len(med_figs) == 1
        assert "Category Counts" in med_figs[0].axes[0].get_title()
    finally:
        close_figures(med_figs)

    high_plan = select_plots(validate_selection(df, ("high",), types="categorical"))
    assert high_plan.plot_kinds == ("bar",)
    high_figs = plot_categorical(df, high_plan)
    try:
        assert len(high_figs) == 1
        assert "Top 15 Categories" in high_figs[0].axes[0].get_title()
        tick_texts = [t.get_text() for t in high_figs[0].axes[0].get_yticklabels()]
        assert any(txt.startswith("Other (") for txt in tick_texts)
    finally:
        close_figures(high_figs)

    const_plan = select_plots(validate_selection(df, ("const",), types="categorical"))
    empty_plan = select_plots(validate_selection(df, ("empty",), types="categorical"))
    assert plot_categorical(df, const_plan) == []
    assert plot_categorical(df, empty_plan) == []
    assert plot_pie(df["high"], label="high") is None
    assert plt.get_fignums() == []


def test_plot_categorical_handles_unused_categories_and_type_collisions() -> None:
    df = pd.DataFrame(
        {
            "unused_cat": pd.Categorical(
                ["a", "a", "b", "b", "a", "b", "a"],
                categories=["a", "b", "unused_val"],
            ),
            "mixed_collision": pd.Series([1, 1, "1", "1", "1", 2, "2"], dtype=object),
        }
    )

    unused_plan = select_plots(validate_selection(df, ("unused_cat",), types="categorical"))
    unused_figs = plot_categorical(df, unused_plan)
    try:
        assert len(unused_figs) == 2
        tick_texts = [t.get_text() for t in unused_figs[0].axes[0].get_xticklabels()]
        assert "unused_val" not in tick_texts
    finally:
        close_figures(unused_figs)

    mixed_plan = select_plots(validate_selection(df, ("mixed_collision",), types="categorical"))
    mixed_figs = plot_categorical(df, mixed_plan)
    try:
        assert len(mixed_figs) == 2
        tick_texts = [t.get_text() for t in mixed_figs[0].axes[0].get_xticklabels()]
        assert "1 (str)" in tick_texts
        assert "1 (int)" in tick_texts
    finally:
        close_figures(mixed_figs)

    assert plt.get_fignums() == []


def test_plot_categorical_error_handling_cleans_up_figures() -> None:
    df = pd.DataFrame({"c": ["a", "b", "a", "b"]})
    sel = validate_selection(df, ("c",), types="categorical")

    bad_combo = PlotPlan(
        combination="single_numerical",
        columns=sel.selected_columns,
        plot_kinds=(),
    )
    with pytest.raises(ConfigurationError):
        plot_categorical(df, bad_combo)

    bad_kind = PlotPlan(
        combination="single_categorical",
        columns=sel.selected_columns,
        plot_kinds=("count", "unknown_kind"),
    )
    with pytest.raises(ConfigurationError):
        plot_categorical(df, bad_kind)

    assert plt.get_fignums() == []


def test_plot_categorical_horizontal_bar_order_and_other_at_bottom() -> None:
    values = ["TopTier"] * 12 + ["SecondTier"] * 8
    for idx in range(18):
        values.extend([f"Cat_{idx:02d}"] * (2 if idx < 13 else 1))
    df = pd.DataFrame({"tier": values})

    plan = select_plots(validate_selection(df, ("tier",), types="categorical"))
    assert plan.plot_kinds == ("bar",)

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        figs = plot_categorical(df, plan)
        try:
            assert len(figs) == 1
            ax = figs[0].axes[0]
            assert bool(ax.yaxis_inverted()) is True
            labels = [tick.get_text() for tick in ax.get_yticklabels()]
            assert labels[0] == "TopTier"
            assert labels[1] == "SecondTier"
            assert labels[-1] == "Other (5)"
            figs[0].canvas.draw()
            assert all(float(t).is_integer() for t in ax.get_xticks())
        finally:
            close_figures(figs)

    assert recorded == []
    assert plt.get_fignums() == []


def test_plot_categorical_long_shared_prefix_labels_stay_unique() -> None:
    long_cats = [f"Enterprise_Product_Suite_Category_{i:02d}" for i in range(20)]
    long_vals = [cat for i, cat in enumerate(long_cats) for _ in range(3 if i < 5 else 2)]
    pie_vals = ([f"Extremely_Long_Customer_Tier_Name_{i}" for i in range(5)] * 10)[: len(long_vals)]

    df = pd.DataFrame({"long_bar": long_vals, "long_pie": pie_vals})

    bar_plan = select_plots(validate_selection(df, ("long_bar",), types="categorical"))
    bar_figs = plot_categorical(df, bar_plan)
    try:
        ax = bar_figs[0].axes[0]
        labels = [tick.get_text() for tick in ax.get_yticklabels()]
        assert len(labels) == 16
        assert len(set(labels)) == 16
        assert labels[-1].startswith("Other (")
    finally:
        close_figures(bar_figs)

    pie_plan = select_plots(validate_selection(df, ("long_pie",), types="categorical"))
    assert pie_plan.plot_kinds == ("count", "pie")
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        pie_figs = plot_categorical(df, pie_plan)
        try:
            assert len(pie_figs) == 2
            count_labels = [tick.get_text() for tick in pie_figs[0].axes[0].get_yticklabels()]
            assert len(count_labels) == 5
            assert len(set(count_labels)) == 5
            legend = pie_figs[1].axes[0].get_legend()
            assert legend is not None
            legend_texts = [t.get_text() for t in legend.get_texts()]
            assert len(legend_texts) == 5
            assert len(set(legend_texts)) == 5
        finally:
            close_figures(pie_figs)

    assert recorded == []
    assert plt.get_fignums() == []
