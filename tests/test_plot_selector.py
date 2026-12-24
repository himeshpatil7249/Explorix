"""Tests for explorix.core.plot_selector."""

from __future__ import annotations

import numpy as np
import pandas as pd

from explorix.core.plot_selector import select_plots
from explorix.core.validator import validate_selection


def test_plot_selector_single_numerical_and_safeguards() -> None:
    df = pd.DataFrame(
        {
            "normal": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "tiny": [1.0, 2.0, 3.0, np.nan, np.nan, np.nan],
            "constant": [5.0] * 6,
            "all_inf": [np.inf, -np.inf, np.inf, np.nan, np.nan, np.nan],
        }
    )

    plan_normal = select_plots(validate_selection(df, ("normal",), types="numerical"))
    assert plan_normal.combination == "single_numerical"
    assert plan_normal.plot_kinds == ("histogram", "kde", "box")
    assert plan_normal.skipped_reasons == ()

    # Too few points for KDE (3 points < 5) -> histogram and box only
    plan_tiny = select_plots(validate_selection(df, ("tiny",), types="numerical"))
    assert plan_tiny.plot_kinds == ("histogram", "box")
    assert len(plan_tiny.skipped_reasons) == 1

    # Constant and all-inf columns must produce zero plots
    plan_const = select_plots(validate_selection(df, ("constant",), types="numerical"))
    assert plan_const.plot_kinds == ()
    assert plan_const.skipped_reasons

    plan_inf = select_plots(validate_selection(df, ("all_inf",), types="numerical"))
    assert plan_inf.plot_kinds == ()


def test_plot_selector_single_categorical_cardinality_rules() -> None:
    n = 30
    df = pd.DataFrame(
        {
            "low": ["A", "B", "C"] * 10,
            "medium": [f"M{i % 8}" for i in range(n)],
            "high": [f"H{i % 20}" for i in range(n)],
            "const": ["same"] * n,
            "empty": [None] * n,
        }
    )

    low_plan = select_plots(validate_selection(df, ("low",), types="categorical"))
    assert low_plan.combination == "single_categorical"
    assert low_plan.plot_kinds == ("count", "pie")

    med_plan = select_plots(validate_selection(df, ("medium",), types="categorical"))
    assert med_plan.plot_kinds == ("count",)
    assert "Pie chart skipped" in med_plan.skipped_reasons[0]

    high_plan = select_plots(validate_selection(df, ("high",), types="categorical"))
    assert high_plan.plot_kinds == ("bar",)
    assert "Top-K" in high_plan.skipped_reasons[0]

    assert select_plots(validate_selection(df, ("const",), types="categorical")).plot_kinds == ()
    assert select_plots(validate_selection(df, ("empty",), types="categorical")).plot_kinds == ()


def test_plot_selector_numerical_numerical_rules() -> None:
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, np.nan],
            "y": [2.0, 4.0, 6.0, 8.0, 10.0],
            "const": [5.0, 5.0, 5.0, 5.0, 5.0],
            "tiny_x": [1.0, 2.0, np.nan, np.nan, np.nan],
            "tiny_y": [3.0, 5.0, np.nan, np.nan, np.nan],
        }
    )

    pair_plan = select_plots(validate_selection(df, ("x", "y"), types=("numerical", "numerical")))
    assert pair_plan.combination == "numerical_numerical"
    assert pair_plan.plot_kinds == ("scatter", "regression")

    # 2 paired observations -> scatter only, regression skipped
    tiny_plan = select_plots(
        validate_selection(df, ("tiny_x", "tiny_y"), types=("numerical", "numerical"))
    )
    assert tiny_plan.plot_kinds == ("scatter",)
    assert "Regression plot skipped" in tiny_plan.skipped_reasons[0]

    # Constant column in pair -> zero plots
    const_plan = select_plots(
        validate_selection(df, ("x", "const"), types=("numerical", "numerical"))
    )
    assert const_plan.plot_kinds == ()


def test_plot_selector_numerical_categorical_both_orders_and_safeguards() -> None:
    df = pd.DataFrame(
        {
            "dept": ["Eng", "Eng", "Eng", "Sales", "Sales", "Sales"],
            "salary": [100.0, 110.0, 120.0, 70.0, 80.0, 90.0],
            "small_dept": ["A", "B", "A", None, None, None],
            "small_sal": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "const_sal": [50.0] * 6,
        }
    )

    plan_cat_num = select_plots(
        validate_selection(df, ("dept", "salary"), types=("categorical", "numerical"))
    )
    plan_num_cat = select_plots(
        validate_selection(df, ("salary", "dept"), types=("numerical", "categorical"))
    )

    assert plan_cat_num.combination == "numerical_categorical"
    assert plan_num_cat.combination == "numerical_categorical"
    # Canonical order always puts numerical first, categorical second
    assert plan_cat_num.columns[0].ref.display_name == "salary"
    assert plan_cat_num.columns[1].ref.display_name == "dept"
    assert plan_cat_num.columns == plan_num_cat.columns
    assert plan_cat_num.plot_kinds == ("box", "violin", "summary_bar")

    # Fewer than 6 paired rows skips violin plot cleanly
    small_plan = select_plots(
        validate_selection(df, ("small_sal", "small_dept"), types=("numerical", "categorical"))
    )
    assert small_plan.plot_kinds == ("box", "summary_bar")
    assert "Violin plot skipped" in small_plan.skipped_reasons[0]

    # Constant numerical across groups skips all plots
    const_plan = select_plots(
        validate_selection(df, ("const_sal", "dept"), types=("numerical", "categorical"))
    )
    assert const_plan.plot_kinds == ()


def test_plot_selector_categorical_categorical_rules() -> None:
    df = pd.DataFrame(
        {
            "region": ["East", "West", "East", "West"],
            "tier": ["Gold", "Silver", "Silver", "Gold"],
            "single": ["Only", "Only", "Only", "Only"],
            "disjoint_a": ["X", "Y", None, None],
            "disjoint_b": [None, None, "P", "Q"],
        }
    )

    plan = select_plots(
        validate_selection(df, ("region", "tier"), types=("categorical", "categorical"))
    )
    assert plan.combination == "categorical_categorical"
    assert plan.plot_kinds == ("grouped_bar", "stacked_bar")

    assert (
        select_plots(
            validate_selection(df, ("region", "single"), types=("categorical", "categorical"))
        ).plot_kinds
        == ()
    )
    assert (
        select_plots(
            validate_selection(
                df,
                ("disjoint_a", "disjoint_b"),
                types=("categorical", "categorical"),
            )
        ).plot_kinds
        == ()
    )
