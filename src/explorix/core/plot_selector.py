"""Pure plot-selection rules mapping validated DataFrame selections to chart plans.

This module intentionally has zero Matplotlib or Seaborn dependencies: it only
inspects column types and minimal data suitability conditions (such as sample size,
constant values, missingness, and category counts) to decide which plots make sense.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from explorix.core.validator import SelectedColumn, SelectionResult
from explorix.plotting.data_prep import (
    extract_finite_numeric_values,
    extract_non_null_value_counts,
    extract_paired_finite_numeric,
    extract_paired_numeric_categorical,
)

CombinationType = Literal[
    "single_numerical",
    "single_categorical",
    "numerical_numerical",
    "numerical_categorical",
    "categorical_categorical",
]

DEFAULT_MAX_CHART_CATEGORIES = 15
DEFAULT_PIE_MAX_CATEGORIES = 5
_MIN_KDE_OBSERVATIONS = 5
_MIN_KDE_UNIQUE_VALUES = 3
_MIN_REGRESSION_OBSERVATIONS = 3
_MIN_VIOLIN_OBSERVATIONS = 6


@dataclass(frozen=True, slots=True)
class PlotPlan:
    """Ordered list of suitable plots and skip explanations for a column selection.

    For ``numerical_categorical`` plans, ``columns`` is normalized so
    ``columns[0]`` is always the numerical column and ``columns[1]`` is always
    the categorical column, regardless of argument order.
    """

    combination: CombinationType
    columns: tuple[SelectedColumn, ...]
    plot_kinds: tuple[str, ...]
    skipped_reasons: tuple[str, ...] = ()


def _select_single_numerical(col: SelectedColumn, series: pd.Series) -> PlotPlan:
    finite, _, _ = extract_finite_numeric_values(series)
    n = finite.size
    if n < 2:
        return PlotPlan(
            combination="single_numerical",
            columns=(col,),
            plot_kinds=(),
            skipped_reasons=(
                f"Column {col.ref.display_name!r} needs at least 2 finite numeric values.",
            ),
        )

    n_unique = int(np.unique(finite).size)
    spread = float(np.ptp(finite))
    if n_unique < 2 or not np.isfinite(spread) or spread <= 0.0:
        return PlotPlan(
            combination="single_numerical",
            columns=(col,),
            plot_kinds=(),
            skipped_reasons=(
                f"Column {col.ref.display_name!r} is constant and cannot be plotted meaningfully.",
            ),
        )

    kinds: list[str] = ["histogram"]
    skipped: list[str] = []

    if (
        n >= _MIN_KDE_OBSERVATIONS
        and n_unique >= _MIN_KDE_UNIQUE_VALUES
        and float(np.std(finite)) > 0.0
    ):
        kinds.append("kde")
    else:
        skipped.append(
            f"KDE skipped for {col.ref.display_name!r}: needs at least "
            f"{_MIN_KDE_OBSERVATIONS} finite values and {_MIN_KDE_UNIQUE_VALUES} unique values."
        )

    kinds.append("box")
    return PlotPlan(
        combination="single_numerical",
        columns=(col,),
        plot_kinds=tuple(kinds),
        skipped_reasons=tuple(skipped),
    )


def _select_single_categorical(
    col: SelectedColumn,
    series: pd.Series,
    *,
    max_chart_categories: int,
    pie_max_categories: int,
) -> PlotPlan:
    vc, _ = extract_non_null_value_counts(series)
    n_obs = int(vc.sum())
    n_unique = int(vc.size)

    if n_obs == 0:
        return PlotPlan(
            combination="single_categorical",
            columns=(col,),
            plot_kinds=(),
            skipped_reasons=(f"Column {col.ref.display_name!r} has only missing values.",),
        )
    if n_unique < 2:
        return PlotPlan(
            combination="single_categorical",
            columns=(col,),
            plot_kinds=(),
            skipped_reasons=(
                f"Column {col.ref.display_name!r} has only 1 unique category (constant).",
            ),
        )

    kinds: list[str] = []
    skipped: list[str] = []

    if n_unique <= max_chart_categories:
        kinds.append("count")
        if n_unique <= pie_max_categories:
            kinds.append("pie")
        else:
            skipped.append(
                f"Pie chart skipped for {col.ref.display_name!r}: "
                f"{n_unique} categories exceeds limit of {pie_max_categories}."
            )
    else:
        kinds.append("bar")
        skipped.append(
            f"Full count and pie charts skipped for {col.ref.display_name!r}: "
            f"{n_unique} categories exceeds {max_chart_categories}; using Top-K bar chart."
        )

    return PlotPlan(
        combination="single_categorical",
        columns=(col,),
        plot_kinds=tuple(kinds),
        skipped_reasons=tuple(skipped),
    )


def _select_num_num(
    left: SelectedColumn,
    right: SelectedColumn,
    left_series: pd.Series,
    right_series: pd.Series,
) -> PlotPlan:
    x, y = extract_paired_finite_numeric(left_series, right_series)
    n = x.size
    if n < 2:
        return PlotPlan(
            combination="numerical_numerical",
            columns=(left, right),
            plot_kinds=(),
            skipped_reasons=("Fewer than 2 paired finite observations to plot.",),
        )

    x_unique = int(np.unique(x).size)
    y_unique = int(np.unique(y).size)
    x_spread = float(np.ptp(x))
    y_spread = float(np.ptp(y))

    if (
        x_unique < 2
        or y_unique < 2
        or not np.isfinite(x_spread)
        or not np.isfinite(y_spread)
        or x_spread <= 0.0
        or y_spread <= 0.0
    ):
        return PlotPlan(
            combination="numerical_numerical",
            columns=(left, right),
            plot_kinds=(),
            skipped_reasons=("At least one column is constant across paired rows.",),
        )

    kinds: list[str] = ["scatter"]
    skipped: list[str] = []

    if n >= _MIN_REGRESSION_OBSERVATIONS and float(np.std(x)) > 0.0 and float(np.std(y)) > 0.0:
        kinds.append("regression")
    else:
        skipped.append(
            f"Regression plot skipped: needs at least {_MIN_REGRESSION_OBSERVATIONS} paired rows."
        )

    return PlotPlan(
        combination="numerical_numerical",
        columns=(left, right),
        plot_kinds=tuple(kinds),
        skipped_reasons=tuple(skipped),
    )


def _select_num_cat(
    num_col: SelectedColumn,
    cat_col: SelectedColumn,
    num_series: pd.Series,
    cat_series: pd.Series,
) -> PlotPlan:
    num_vals, cat_vals = extract_paired_numeric_categorical(num_series, cat_series)
    n = num_vals.size
    if n < 2:
        return PlotPlan(
            combination="numerical_categorical",
            columns=(num_col, cat_col),
            plot_kinds=(),
            skipped_reasons=("Fewer than 2 paired non-null observations to compare.",),
        )

    num_spread = float(np.ptp(num_vals))
    if int(np.unique(num_vals).size) < 2 or not np.isfinite(num_spread) or num_spread <= 0.0:
        return PlotPlan(
            combination="numerical_categorical",
            columns=(num_col, cat_col),
            plot_kinds=(),
            skipped_reasons=(
                f"Numerical column {num_col.ref.display_name!r} is constant across paired rows.",
            ),
        )

    vc, _ = extract_non_null_value_counts(cat_vals)
    if vc.size < 2:
        return PlotPlan(
            combination="numerical_categorical",
            columns=(num_col, cat_col),
            plot_kinds=(),
            skipped_reasons=(
                f"Categorical column {cat_col.ref.display_name!r} needs at least 2 groups.",
            ),
        )

    kinds: list[str] = ["box"]
    skipped: list[str] = []

    groups_with_multiple = int((vc >= 2).sum())
    if n >= _MIN_VIOLIN_OBSERVATIONS and groups_with_multiple >= 2:
        kinds.append("violin")
    else:
        skipped.append(
            "Violin plot skipped: needs at least 6 observations and 2 groups with >= 2 rows each."
        )

    kinds.append("summary_bar")
    return PlotPlan(
        combination="numerical_categorical",
        columns=(num_col, cat_col),
        plot_kinds=tuple(kinds),
        skipped_reasons=tuple(skipped),
    )


def _select_cat_cat(
    left: SelectedColumn,
    right: SelectedColumn,
    left_series: pd.Series,
    right_series: pd.Series,
) -> PlotPlan:
    mask = left_series.notna() & right_series.notna()
    n_paired = int(mask.sum())
    if n_paired == 0:
        return PlotPlan(
            combination="categorical_categorical",
            columns=(left, right),
            plot_kinds=(),
            skipped_reasons=("No rows have non-null values in both categorical columns.",),
        )

    left_vc, _ = extract_non_null_value_counts(left_series[mask])
    right_vc, _ = extract_non_null_value_counts(right_series[mask])
    if left_vc.size < 2 or right_vc.size < 2:
        return PlotPlan(
            combination="categorical_categorical",
            columns=(left, right),
            plot_kinds=(),
            skipped_reasons=("Each categorical column needs at least 2 non-null categories.",),
        )

    return PlotPlan(
        combination="categorical_categorical",
        columns=(left, right),
        plot_kinds=("grouped_bar", "stacked_bar"),
    )


def select_plots(
    selection: SelectionResult,
    *,
    max_chart_categories: int = DEFAULT_MAX_CHART_CATEGORIES,
    pie_max_categories: int = DEFAULT_PIE_MAX_CATEGORIES,
) -> PlotPlan:
    """Choose suitable plot kinds for a validated 1-or-2 column selection."""
    df = selection.df
    cols = selection.selected_columns

    if len(cols) == 1:
        col = cols[0]
        series = df.iloc[:, col.ref.position]
        if col.declared_type == "numerical":
            return _select_single_numerical(col, series)
        return _select_single_categorical(
            col,
            series,
            max_chart_categories=max_chart_categories,
            pie_max_categories=pie_max_categories,
        )

    left, right = cols[0], cols[1]
    left_series = df.iloc[:, left.ref.position]
    right_series = df.iloc[:, right.ref.position]

    if left.declared_type == "numerical" and right.declared_type == "numerical":
        return _select_num_num(left, right, left_series, right_series)

    if left.declared_type == "categorical" and right.declared_type == "categorical":
        return _select_cat_cat(left, right, left_series, right_series)

    if left.declared_type == "numerical":
        return _select_num_cat(left, right, left_series, right_series)
    return _select_num_cat(right, left, right_series, left_series)
