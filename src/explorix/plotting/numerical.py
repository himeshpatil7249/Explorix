"""Single-column numerical plotting functions (Histogram, KDE, Box plot)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from explorix.exceptions import ConfigurationError

if TYPE_CHECKING:
    from explorix.core.plot_selector import PlotPlan
from explorix.plotting.data_prep import extract_finite_numeric_values, sample_dataframe
from explorix.plotting.styles import (
    DEFAULT_DPI,
    DEFAULT_PALETTE,
    close_figures,
    style_axis,
    style_context,
)

DEFAULT_SAMPLE_SIZE = 100_000


def _choose_histogram_bins(values: np.ndarray) -> int:
    """Pick a safe bin count so extreme outliers do not cause huge memory allocations."""
    unique_count = int(np.unique(values).size)
    if unique_count <= 15:
        return max(2, unique_count)

    try:
        edges = np.histogram_bin_edges(values, bins="auto")
        auto_bins = int(len(edges) - 1)
    except (ValueError, MemoryError):
        auto_bins = 30

    if 3 <= auto_bins <= 50:
        return auto_bins
    return min(40, max(5, int(np.sqrt(values.size))))


def plot_histogram(
    values: np.ndarray,
    *,
    label: str,
    palette: str = DEFAULT_PALETTE,
) -> Figure:
    """Create and return a Histogram Figure for finite numeric values."""
    bins = _choose_histogram_bins(values)
    with style_context(palette) as colors:
        fig, ax = plt.subplots(
            figsize=(6.8, 3.8),
            dpi=DEFAULT_DPI,
            facecolor="white",
            layout="constrained",
        )
        try:
            sns.histplot(
                x=values,
                bins=bins,
                kde=False,
                color=colors[0],
                edgecolor="white",
                alpha=0.85,
                ax=ax,
            )
            style_axis(
                ax,
                title=f"{label} — Histogram",
                xlabel=label,
                ylabel="Count",
                grid_axis="y",
                integer_ticks="y",
            )
        except Exception:
            close_figures([fig])
            raise
    return fig


def plot_kde(
    values: np.ndarray,
    *,
    label: str,
    palette: str = DEFAULT_PALETTE,
) -> Figure | None:
    """Create and return a KDE Figure, or None if kernel density estimation fails."""
    with style_context(palette) as colors:
        fig, ax = plt.subplots(
            figsize=(6.8, 3.8),
            dpi=DEFAULT_DPI,
            facecolor="white",
            layout="constrained",
        )
        try:
            color = colors[1] if len(colors) > 1 else colors[0]
            sns.kdeplot(
                x=values,
                fill=True,
                color=color,
                linewidth=2.0,
                alpha=0.35,
                ax=ax,
            )
            style_axis(
                ax,
                title=f"{label} — Density (KDE)",
                xlabel=label,
                ylabel="Density",
                grid_axis="y",
            )
        except (np.linalg.LinAlgError, ValueError):
            close_figures([fig])
            return None
        except Exception:
            close_figures([fig])
            raise
    return fig


def plot_box(
    values: np.ndarray,
    *,
    label: str,
    palette: str = DEFAULT_PALETTE,
) -> Figure:
    """Create and return a horizontal Box plot Figure for finite numeric values."""
    with style_context(palette) as colors:
        fig, ax = plt.subplots(
            figsize=(6.8, 2.8),
            dpi=DEFAULT_DPI,
            facecolor="white",
            layout="constrained",
        )
        try:
            ax.boxplot(
                values,
                orientation="horizontal",
                patch_artist=True,
                widths=0.45,
                boxprops={"facecolor": colors[0], "edgecolor": "#334155", "alpha": 0.78},
                medianprops={"color": "#0f172a", "linewidth": 1.8},
                whiskerprops={"color": "#475569", "linewidth": 1.1},
                capprops={"color": "#475569", "linewidth": 1.1},
                flierprops={
                    "marker": "o",
                    "markerfacecolor": colors[1] if len(colors) > 1 else colors[0],
                    "markeredgecolor": "#334155",
                    "markersize": 4.0,
                    "alpha": 0.7,
                },
            )
            ax.set_yticks([])
            style_axis(
                ax,
                title=f"{label} — Box Plot",
                xlabel=label,
                grid_axis="x",
            )
        except Exception:
            close_figures([fig])
            raise
    return fig


def plot_numerical(
    df: pd.DataFrame,
    plan: PlotPlan,
    *,
    palette: str = DEFAULT_PALETTE,
    sample_size: int | None = DEFAULT_SAMPLE_SIZE,
) -> list[Figure]:
    """Generate separate numerical Figures strictly following ``plan.plot_kinds``.

    Does not call ``plt.show()``; the caller displays and closes returned figures.
    """
    if plan.combination != "single_numerical":
        raise ConfigurationError(
            f"plot_numerical requires a 'single_numerical' PlotPlan, got {plan.combination!r}."
        )
    if not plan.plot_kinds:
        return []

    col = plan.columns[0]
    sampled_df, _ = sample_dataframe(df, sample_size=sample_size)
    series = sampled_df.iloc[:, col.ref.position]
    values, _, _ = extract_finite_numeric_values(series)
    if values.size < 2:
        return []

    figures: list[Figure] = []
    try:
        for kind in plan.plot_kinds:
            if kind == "histogram":
                figures.append(plot_histogram(values, label=col.ref.display_name, palette=palette))
            elif kind == "kde":
                fig = plot_kde(values, label=col.ref.display_name, palette=palette)
                if fig is not None:
                    figures.append(fig)
            elif kind == "box":
                figures.append(plot_box(values, label=col.ref.display_name, palette=palette))
            else:
                raise ConfigurationError(f"Unsupported numerical plot kind {kind!r}.")
    except Exception:
        close_figures(figures)
        raise

    return figures
