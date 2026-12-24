"""Tests for explorix.plotting.numerical."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import seaborn as sns

from explorix import ConfigurationError
from explorix.core.plot_selector import PlotPlan, select_plots
from explorix.core.validator import validate_selection
from explorix.plotting.numerical import plot_kde, plot_numerical
from explorix.plotting.styles import close_figures


def test_plot_numerical_creates_three_separate_figures_without_calling_show(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_show() -> None:
        raise AssertionError("Plotting functions must not call plt.show().")

    monkeypatch.setattr(plt, "show", _forbid_show)

    rng = np.random.default_rng(42)
    df = pd.DataFrame({"salary": rng.normal(70_000.0, 12_000.0, size=60)})
    snapshot = df.copy(deep=True)

    selection = validate_selection(df, ("salary",), types="numerical")
    plan = select_plots(selection)
    figures = plot_numerical(df, plan)
    try:
        assert len(figures) == 3
        titles = [fig.axes[0].get_title() for fig in figures]
        assert "Histogram" in titles[0]
        assert "KDE" in titles[1]
        assert "Box Plot" in titles[2]
        assert len(plt.get_fignums()) == 3
    finally:
        close_figures(figures)

    assert plt.get_fignums() == []
    pd.testing.assert_frame_equal(df, snapshot)


def test_plot_numerical_follows_selector_for_small_constant_and_inf_columns() -> None:
    df = pd.DataFrame(
        {
            "tiny": [1.0, 2.0, 4.0, np.nan],
            "constant": [5.0] * 4,
            "all_inf": [np.inf, -np.inf, np.inf, np.nan],
        }
    )

    tiny_plan = select_plots(validate_selection(df, ("tiny",), types="numerical"))
    assert tiny_plan.plot_kinds == ("histogram", "box")
    tiny_figs = plot_numerical(df, tiny_plan)
    try:
        assert len(tiny_figs) == 2
        titles = [fig.axes[0].get_title() for fig in tiny_figs]
        assert all("KDE" not in t for t in titles)
    finally:
        close_figures(tiny_figs)

    const_plan = select_plots(validate_selection(df, ("constant",), types="numerical"))
    assert plot_numerical(df, const_plan) == []

    inf_plan = select_plots(validate_selection(df, ("all_inf",), types="numerical"))
    assert plot_numerical(df, inf_plan) == []
    assert plt.get_fignums() == []


def test_plot_numerical_handles_nullable_dtypes_infinities_and_extreme_outliers() -> None:
    vals = [10, 20, 25, 30, 35, 40] * 5 + [1_000_000_000]
    df = pd.DataFrame(
        {
            "nullable_vals": pd.Series([*vals[:-1], pd.NA], dtype="Int64"),
            "with_inf": pd.Series([*vals[:-1], np.inf], dtype="Float64"),
        }
    )

    for col in ("nullable_vals", "with_inf"):
        plan = select_plots(validate_selection(df, (col,), types="numerical"))
        figs = plot_numerical(df, plan)
        try:
            assert len(figs) == 3
        finally:
            close_figures(figs)

    assert plt.get_fignums() == []


def test_plot_kde_singular_error_closes_figure_and_validation_errors_clean_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_linalg(*args: object, **kwargs: object) -> None:
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(sns, "kdeplot", _raise_linalg)
    assert plot_kde(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), label="x") is None
    assert plt.get_fignums() == []

    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    sel = validate_selection(df, ("x",), types="numerical")

    bad_combo = PlotPlan(
        combination="single_categorical",
        columns=sel.selected_columns,
        plot_kinds=(),
    )
    with pytest.raises(ConfigurationError):
        plot_numerical(df, bad_combo)

    bad_kind = PlotPlan(
        combination="single_numerical",
        columns=sel.selected_columns,
        plot_kinds=("histogram", "unknown_kind"),
    )
    with pytest.raises(ConfigurationError):
        plot_numerical(df, bad_kind)

    # Even though "histogram" succeeded before "unknown_kind" raised, no figures leaked!
    assert plt.get_fignums() == []


def test_histogram_uses_integer_count_ticks_on_small_samples() -> None:
    df = pd.DataFrame({"small": [1.0, 2.0, 2.0, 4.0]})
    plan = select_plots(validate_selection(df, ("small",), types="numerical"))
    figs = plot_numerical(df, plan)
    try:
        figs[0].canvas.draw()
        assert all(float(t).is_integer() for t in figs[0].axes[0].get_yticks())
    finally:
        close_figures(figs)
    assert plt.get_fignums() == []
