"""Plotting package for Explorix 1.0."""

from __future__ import annotations

from explorix.plotting.categorical import plot_bar, plot_categorical, plot_count, plot_pie
from explorix.plotting.data_prep import (
    disambiguate_category_labels,
    extract_finite_numeric_values,
    extract_non_null_value_counts,
    extract_paired_finite_numeric,
    extract_paired_numeric_categorical,
    map_series_to_top_categories,
    sample_dataframe,
)
from explorix.plotting.numerical import plot_box, plot_histogram, plot_kde, plot_numerical
from explorix.plotting.relationships import (
    plot_grouped_bar,
    plot_grouped_box,
    plot_grouped_violin,
    plot_regression,
    plot_relationships,
    plot_scatter,
    plot_stacked_bar,
    plot_summary_bar,
)
from explorix.plotting.styles import (
    close_figures,
    create_figure,
    display_and_close_figures,
    get_palette_colors,
    style_axis,
    style_context,
)

__all__ = [
    "close_figures",
    "create_figure",
    "disambiguate_category_labels",
    "display_and_close_figures",
    "extract_finite_numeric_values",
    "extract_non_null_value_counts",
    "extract_paired_finite_numeric",
    "extract_paired_numeric_categorical",
    "get_palette_colors",
    "map_series_to_top_categories",
    "plot_bar",
    "plot_box",
    "plot_categorical",
    "plot_count",
    "plot_grouped_bar",
    "plot_grouped_box",
    "plot_grouped_violin",
    "plot_histogram",
    "plot_kde",
    "plot_numerical",
    "plot_pie",
    "plot_regression",
    "plot_relationships",
    "plot_scatter",
    "plot_stacked_bar",
    "plot_summary_bar",
    "sample_dataframe",
    "style_axis",
    "style_context",
]
