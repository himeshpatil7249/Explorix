"""Centralized Matplotlib/Seaborn styling, figure creation, display, and cleanup."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any, Literal

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from explorix.exceptions import VisualizationError
from explorix.utils.formatting import truncate_label

DEFAULT_PALETTE = "deep"
DEFAULT_DPI = 100
_BASE_RC_OVERRIDES: dict[str, Any] = {
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.8,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
}


def get_palette_colors(palette: str = DEFAULT_PALETTE, n_colors: int = 6) -> list[Any]:
    """Return a validated list of RGB color tuples from a Seaborn color palette."""
    try:
        return list(sns.color_palette(palette, n_colors=n_colors))
    except Exception as exc:
        raise VisualizationError(f"Invalid Seaborn color palette {palette!r}: {exc}") from exc


@contextmanager
def style_context(palette: str = DEFAULT_PALETTE) -> Iterator[list[Any]]:
    """Temporarily apply Explorix Seaborn styling without mutating global rcParams."""
    colors = get_palette_colors(palette)
    with sns.axes_style("whitegrid", rc=_BASE_RC_OVERRIDES), sns.color_palette(colors):
        yield colors


def create_figure(
    *,
    figsize: tuple[float, float] = (7.0, 4.2),
    dpi: int = DEFAULT_DPI,
    palette: str = DEFAULT_PALETTE,
) -> tuple[Figure, Axes, list[Any]]:
    """Create and return a styled Matplotlib ``(fig, ax, colors)`` tuple.

    The caller is responsible for closing ``fig`` (for example via
    ``display_and_close_figures()`` or ``close_figures()``).
    """
    with style_context(palette) as colors:
        fig, ax = plt.subplots(
            figsize=figsize,
            dpi=dpi,
            facecolor="white",
            layout="constrained",
        )
    return fig, ax, colors


def style_axis(
    ax: Axes,
    *,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    grid_axis: str = "both",
    integer_ticks: Literal["x", "y"] | None = None,
) -> None:
    """Apply consistent axis formatting, truncated labels, and clean spines."""
    if title:
        ax.set_title(
            truncate_label(title, 70),
            pad=10,
            color="#0f172a",
            fontweight="bold",
        )
    if xlabel:
        ax.set_xlabel(truncate_label(xlabel, 50), color="#334155")
    if ylabel:
        ax.set_ylabel(truncate_label(ylabel, 50), color="#334155")

    if integer_ticks == "x":
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    elif integer_ticks == "y":
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    elif integer_ticks is not None:
        raise VisualizationError(f"integer_ticks must be 'x', 'y', or None, got {integer_ticks!r}.")

    ax.tick_params(colors="#475569")
    ax.grid(True, axis=grid_axis, alpha=0.7)
    sns.despine(ax=ax, top=True, right=True)


def close_figures(figures: Sequence[Figure]) -> None:
    """Close every provided Matplotlib figure cleanly."""
    for fig in figures:
        plt.close(fig)


def display_and_close_figures(figures: Sequence[Figure]) -> None:
    """Display all collected figures once via ``plt.show()``, then always close them."""
    if not figures:
        return
    try:
        plt.show()
    finally:
        close_figures(figures)
