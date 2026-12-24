"""Public API for Explorix data visualization."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd
from matplotlib.figure import Figure

from explorix.core.plot_selector import select_plots
from explorix.core.validator import validate_selection
from explorix.plotting.categorical import plot_categorical
from explorix.plotting.numerical import plot_numerical
from explorix.plotting.relationships import plot_relationships
from explorix.plotting.styles import close_figures, display_and_close_figures
from explorix.utils.logging import get_logger

_logger = get_logger("api")


def visualize(
    df: pd.DataFrame,
    *columns: Any,
    types: Sequence[str] | str,
) -> None:
    """Validate selected DataFrame columns, generate suitable plots, and display them.

    Parameters
    ----------
    df:
        Input Pandas DataFrame (preserved unchanged).
    *columns:
        One or two column names from ``df``.
    types:
        Column type(s) corresponding to ``columns`` (``"numerical"`` or
        ``"categorical"``). A single string such as ``types="numerical"`` is
        accepted when one column is selected.
    """
    selection = validate_selection(df, columns, types)
    plan = select_plots(selection)

    for reason in plan.skipped_reasons:
        _logger.info("%s", reason)

    if not plan.plot_kinds:
        return

    figures: list[Figure] = []
    try:
        if plan.combination == "single_numerical":
            figures = plot_numerical(selection.df, plan)
        elif plan.combination == "single_categorical":
            figures = plot_categorical(selection.df, plan)
        else:
            figures = plot_relationships(selection.df, plan)

        display_and_close_figures(figures)
    except Exception:
        close_figures(figures)
        raise
