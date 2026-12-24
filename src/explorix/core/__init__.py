"""Core validation and plot-selection components for Explorix 1.0."""

from __future__ import annotations

from explorix.core.plot_selector import CombinationType, PlotPlan, select_plots
from explorix.core.validator import (
    SUPPORTED_COLUMN_TYPES,
    ColumnRef,
    SelectedColumn,
    SelectionResult,
    build_column_refs,
    is_series_hashable,
    validate_selection,
)

__all__ = [
    "SUPPORTED_COLUMN_TYPES",
    "ColumnRef",
    "CombinationType",
    "PlotPlan",
    "SelectedColumn",
    "SelectionResult",
    "build_column_refs",
    "is_series_hashable",
    "select_plots",
    "validate_selection",
]
