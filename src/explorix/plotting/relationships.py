"""Two-column relationship plotting functions for Explorix 1.0."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from explorix.exceptions import ConfigurationError
from explorix.plotting.data_prep import (
    extract_paired_finite_numeric,
    extract_paired_numeric_categorical,
    map_series_to_top_categories,
    sample_dataframe,
)
from explorix.plotting.styles import (
    DEFAULT_DPI,
    DEFAULT_PALETTE,
    close_figures,
    get_palette_colors,
    style_axis,
    style_context,
)
from explorix.utils.formatting import truncate_label

if TYPE_CHECKING:
    from explorix.core.plot_selector import PlotPlan

DEFAULT_RELATIONSHIP_SAMPLE_SIZE = 25_000
_MAX_NUM_CAT_GROUPS = 12
_MAX_CAT_PRIMARY_GROUPS = 10
_MAX_CAT_SECONDARY_GROUPS = 6


def plot_scatter(
    x: np.ndarray,
    y: np.ndarray,
    *,
    xlabel: str,
    ylabel: str,
    palette: str = DEFAULT_PALETTE,
) -> Figure:
    """Create and return a Scatter plot Figure for paired numeric values."""
    n = x.size
    alpha = 0.78 if n <= 500 else (0.48 if n <= 5_000 else 0.28)
    size = 38 if n <= 500 else (24 if n <= 5_000 else 14)

    with style_context(palette) as colors:
        fig, ax = plt.subplots(
            figsize=(6.8, 4.4),
            dpi=DEFAULT_DPI,
            facecolor="white",
            layout="constrained",
        )
        try:
            sns.scatterplot(
                x=x,
                y=y,
                color=colors[0],
                alpha=alpha,
                s=size,
                edgecolor="white" if n <= 500 else "none",
                ax=ax,
            )
            style_axis(
                ax,
                title=f"{ylabel} vs {xlabel} — Scatter Plot",
                xlabel=xlabel,
                ylabel=ylabel,
            )
        except Exception:
            close_figures([fig])
            raise
    return fig


def plot_regression(
    x: np.ndarray,
    y: np.ndarray,
    *,
    xlabel: str,
    ylabel: str,
    palette: str = DEFAULT_PALETTE,
) -> Figure | None:
    """Create and return a Regression plot Figure when data has sufficient variance."""
    n = x.size
    if (
        n < 3
        or int(np.unique(x).size) < 2
        or int(np.unique(y).size) < 2
        or float(np.std(x)) <= 0.0
        or float(np.std(y)) <= 0.0
    ):
        return None

    corr = float(np.corrcoef(x, y)[0, 1])
    corr_label = f" (r = {corr:.2f})" if np.isfinite(corr) else ""

    with style_context(palette) as colors:
        fig, ax = plt.subplots(
            figsize=(6.8, 4.4),
            dpi=DEFAULT_DPI,
            facecolor="white",
            layout="constrained",
        )
        try:
            line_color = colors[1] if len(colors) > 1 else colors[0]
            sns.regplot(
                x=x,
                y=y,
                ci=95 if n >= 4 else None,
                scatter_kws={
                    "color": colors[0],
                    "alpha": 0.55 if n <= 5_000 else 0.25,
                    "s": 28 if n <= 5_000 else 14,
                },
                line_kws={"color": line_color, "linewidth": 2.0},
                ax=ax,
            )
            style_axis(
                ax,
                title=f"{ylabel} vs {xlabel} — Regression Fit{corr_label}",
                xlabel=xlabel,
                ylabel=ylabel,
            )
        except Exception:
            close_figures([fig])
            raise
    return fig


def _prepare_num_cat_frame(
    num_series: pd.Series,
    cat_series: pd.Series,
    *,
    max_categories: int = _MAX_NUM_CAT_GROUPS,
) -> tuple[pd.DataFrame, list[str]]:
    num_vals, cat_vals = extract_paired_numeric_categorical(num_series, cat_series)
    if num_vals.size < 2:
        return pd.DataFrame(), []

    mapped_cat, ordered_labels = map_series_to_top_categories(
        cat_vals.reset_index(drop=True),
        max_categories=max_categories,
        include_other=False,
        max_label_len=20,
    )
    valid_mask = mapped_cat.notna().to_numpy(dtype=bool, copy=False)
    if not valid_mask.any():
        return pd.DataFrame(), []

    frame = pd.DataFrame(
        {
            "value": num_vals[valid_mask],
            "category": mapped_cat[valid_mask].astype(str).to_numpy(),
        }
    )
    present_labels = [lbl for lbl in ordered_labels if lbl in set(frame["category"])]
    return frame, present_labels


def _should_use_horizontal_groups(labels: list[str]) -> bool:
    return len(labels) > 6 or any(len(lbl) > 10 for lbl in labels)


def plot_grouped_box(
    frame: pd.DataFrame,
    ordered_labels: list[str],
    *,
    num_label: str,
    cat_label: str,
    palette: str = DEFAULT_PALETTE,
) -> Figure | None:
    """Create and return a grouped Box plot Figure comparing numeric values per category."""
    if frame.empty or len(ordered_labels) < 2:
        return None

    groups = [frame.loc[frame["category"] == lbl, "value"].to_numpy() for lbl in ordered_labels]
    horizontal = _should_use_horizontal_groups(ordered_labels)
    figsize = (
        (7.2, max(3.6, 0.48 * len(ordered_labels) + 1.2))
        if horizontal
        else (max(6.2, 0.9 * len(ordered_labels) + 1.8), 4.4)
    )
    colors = get_palette_colors(palette, n_colors=len(ordered_labels))

    with style_context(palette):
        fig, ax = plt.subplots(
            figsize=figsize,
            dpi=DEFAULT_DPI,
            facecolor="white",
            layout="constrained",
        )
        try:
            display_groups = list(reversed(groups)) if horizontal else groups
            display_labels = list(reversed(ordered_labels)) if horizontal else ordered_labels
            display_colors = list(reversed(colors)) if horizontal else colors

            bp = ax.boxplot(
                display_groups,
                tick_labels=display_labels,
                orientation="horizontal" if horizontal else "vertical",
                patch_artist=True,
                medianprops={"color": "#0f172a", "linewidth": 1.6},
                whiskerprops={"color": "#475569", "linewidth": 1.0},
                capprops={"color": "#475569", "linewidth": 1.0},
                flierprops={"marker": "o", "markersize": 3.5, "alpha": 0.6},
            )
            for patch, color in zip(bp["boxes"], display_colors, strict=True):
                patch.set_facecolor(color)
                patch.set_edgecolor("#334155")
                patch.set_alpha(0.78)

            if not horizontal and any(len(lbl) > 8 for lbl in ordered_labels):
                ax.tick_params(axis="x", rotation=18)

            style_axis(
                ax,
                title=f"{num_label} by {cat_label} — Box Plot",
                xlabel=num_label if horizontal else cat_label,
                ylabel=cat_label if horizontal else num_label,
                grid_axis="x" if horizontal else "y",
            )
        except Exception:
            close_figures([fig])
            raise
    return fig


def plot_grouped_violin(
    frame: pd.DataFrame,
    ordered_labels: list[str],
    *,
    num_label: str,
    cat_label: str,
    palette: str = DEFAULT_PALETTE,
) -> Figure | None:
    """Create and return a grouped Violin plot Figure when groups have enough samples."""
    if frame.empty or len(ordered_labels) < 2 or frame.shape[0] < 6:
        return None
    counts = frame["category"].value_counts()
    if int((counts >= 2).sum()) < 2:
        return None

    horizontal = _should_use_horizontal_groups(ordered_labels)
    figsize = (
        (7.2, max(3.6, 0.5 * len(ordered_labels) + 1.2))
        if horizontal
        else (max(6.2, 0.9 * len(ordered_labels) + 1.8), 4.4)
    )
    colors = get_palette_colors(palette, n_colors=len(ordered_labels))

    with style_context(palette):
        fig, ax = plt.subplots(
            figsize=figsize,
            dpi=DEFAULT_DPI,
            facecolor="white",
            layout="constrained",
        )
        try:
            x_col = "value" if horizontal else "category"
            y_col = "category" if horizontal else "value"
            sns.violinplot(
                data=frame,
                x=x_col,
                y=y_col,
                order=ordered_labels,
                hue="category",
                hue_order=ordered_labels,
                palette=colors,
                inner="quartile",
                legend=False,
                ax=ax,
            )
            if not horizontal and any(len(lbl) > 8 for lbl in ordered_labels):
                ax.tick_params(axis="x", rotation=18)

            style_axis(
                ax,
                title=f"{num_label} by {cat_label} — Violin Plot",
                xlabel=num_label if horizontal else cat_label,
                ylabel=cat_label if horizontal else num_label,
                grid_axis="x" if horizontal else "y",
            )
        except Exception:
            close_figures([fig])
            raise
    return fig


def plot_summary_bar(
    frame: pd.DataFrame,
    ordered_labels: list[str],
    *,
    num_label: str,
    cat_label: str,
    palette: str = DEFAULT_PALETTE,
) -> Figure | None:
    """Create and return a Summary Bar plot Figure showing mean values per category."""
    if frame.empty or len(ordered_labels) < 2:
        return None

    horizontal = _should_use_horizontal_groups(ordered_labels)
    figsize = (
        (7.2, max(3.4, 0.45 * len(ordered_labels) + 1.2))
        if horizontal
        else (max(6.0, 0.9 * len(ordered_labels) + 1.6), 4.3)
    )
    colors = get_palette_colors(palette, n_colors=len(ordered_labels))

    with style_context(palette):
        fig, ax = plt.subplots(
            figsize=figsize,
            dpi=DEFAULT_DPI,
            facecolor="white",
            layout="constrained",
        )
        try:
            x_col = "value" if horizontal else "category"
            y_col = "category" if horizontal else "value"
            sns.barplot(
                data=frame,
                x=x_col,
                y=y_col,
                order=ordered_labels,
                hue="category",
                hue_order=ordered_labels,
                palette=colors,
                estimator="mean",
                errorbar="se",
                legend=False,
                ax=ax,
            )
            if not horizontal and any(len(lbl) > 8 for lbl in ordered_labels):
                ax.tick_params(axis="x", rotation=18)

            style_axis(
                ax,
                title=f"Mean {num_label} by {cat_label} — Summary Bar Plot",
                xlabel=f"Mean {num_label}" if horizontal else cat_label,
                ylabel=cat_label if horizontal else f"Mean {num_label}",
                grid_axis="x" if horizontal else "y",
            )
        except Exception:
            close_figures([fig])
            raise
    return fig


def _prepare_crosstab(
    left_series: pd.Series,
    right_series: pd.Series,
    *,
    max_primary: int = _MAX_CAT_PRIMARY_GROUPS,
    max_secondary: int = _MAX_CAT_SECONDARY_GROUPS,
) -> pd.DataFrame:
    mask = left_series.notna() & right_series.notna()
    if not bool(mask.any()):
        return pd.DataFrame()

    left_clean = left_series[mask].reset_index(drop=True)
    right_clean = right_series[mask].reset_index(drop=True)

    mapped_left, left_order = map_series_to_top_categories(
        left_clean,
        max_categories=max_primary,
        include_other=True,
        max_label_len=20,
    )
    mapped_right, right_order = map_series_to_top_categories(
        right_clean,
        max_categories=max_secondary,
        include_other=True,
        max_label_len=18,
    )

    if len(left_order) < 2 or len(right_order) < 2:
        return pd.DataFrame()

    ct = pd.crosstab(mapped_left.astype(str), mapped_right.astype(str))
    ct = ct.reindex(index=left_order, columns=right_order, fill_value=0)
    return ct


def plot_grouped_bar(
    crosstab: pd.DataFrame,
    *,
    left_label: str,
    right_label: str,
    palette: str = DEFAULT_PALETTE,
) -> Figure | None:
    """Create and return a Grouped Bar plot Figure of category co-occurrence counts."""
    if crosstab.empty or crosstab.shape[0] < 2 or crosstab.shape[1] < 2:
        return None

    n_primary, n_secondary = crosstab.shape
    horizontal = n_primary > 5 or any(len(str(lbl)) > 10 for lbl in crosstab.index)
    colors = get_palette_colors(palette, n_colors=n_secondary)
    figsize = (
        (7.6, max(3.8, 0.55 * n_primary + 1.5))
        if horizontal
        else (max(6.4, 1.15 * n_primary + 1.8), 4.5)
    )

    with style_context(palette):
        fig, ax = plt.subplots(
            figsize=figsize,
            dpi=DEFAULT_DPI,
            facecolor="white",
            layout="constrained",
        )
        try:
            group_pos = np.arange(n_primary, dtype=float)
            bar_width = min(0.8 / n_secondary, 0.28)
            offsets = (np.arange(n_secondary) - (n_secondary - 1) / 2.0) * bar_width

            for idx, sec_name in enumerate(crosstab.columns):
                counts = crosstab[sec_name].to_numpy(dtype=float)
                color = colors[idx]
                if horizontal:
                    ax.barh(
                        group_pos + offsets[idx],
                        counts,
                        height=bar_width * 0.92,
                        color=color,
                        edgecolor="white",
                        label=truncate_label(str(sec_name), 18),
                    )
                else:
                    ax.bar(
                        group_pos + offsets[idx],
                        counts,
                        width=bar_width * 0.92,
                        color=color,
                        edgecolor="white",
                        label=truncate_label(str(sec_name), 18),
                    )

            primary_labels = [str(lbl) for lbl in crosstab.index]
            if horizontal:
                ax.set_yticks(group_pos)
                ax.set_yticklabels(primary_labels)
                ax.invert_yaxis()
                style_axis(
                    ax,
                    title=f"{left_label} vs {right_label} — Grouped Count Bar Plot",
                    xlabel="Count",
                    ylabel=left_label,
                    grid_axis="x",
                    integer_ticks="x",
                )
            else:
                ax.set_xticks(group_pos)
                ax.set_xticklabels(
                    primary_labels,
                    rotation=15 if any(len(lbl) > 8 for lbl in primary_labels) else 0,
                )
                style_axis(
                    ax,
                    title=f"{left_label} vs {right_label} — Grouped Count Bar Plot",
                    xlabel=left_label,
                    ylabel="Count",
                    grid_axis="y",
                    integer_ticks="y",
                )

            ax.legend(
                title=truncate_label(right_label, 20),
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
                frameon=False,
                fontsize=8.5,
            )
        except Exception:
            close_figures([fig])
            raise
    return fig


def plot_stacked_bar(
    crosstab: pd.DataFrame,
    *,
    left_label: str,
    right_label: str,
    palette: str = DEFAULT_PALETTE,
) -> Figure | None:
    """Create and return a 100% normalized Stacked Bar plot Figure."""
    if crosstab.empty or crosstab.shape[0] < 2 or crosstab.shape[1] < 2:
        return None

    row_sums = crosstab.sum(axis=1).replace(0, np.nan)
    pct_table = crosstab.div(row_sums, axis=0).fillna(0.0) * 100.0

    n_primary, n_secondary = pct_table.shape
    horizontal = n_primary > 5 or any(len(str(lbl)) > 10 for lbl in pct_table.index)
    colors = get_palette_colors(palette, n_colors=n_secondary)
    figsize = (
        (7.6, max(3.8, 0.5 * n_primary + 1.4))
        if horizontal
        else (max(6.2, 0.95 * n_primary + 1.8), 4.5)
    )

    with style_context(palette):
        fig, ax = plt.subplots(
            figsize=figsize,
            dpi=DEFAULT_DPI,
            facecolor="white",
            layout="constrained",
        )
        try:
            positions = np.arange(n_primary, dtype=float)
            cumulative = np.zeros(n_primary, dtype=float)

            for idx, sec_name in enumerate(pct_table.columns):
                vals = pct_table[sec_name].to_numpy(dtype=float)
                color = colors[idx]
                if horizontal:
                    ax.barh(
                        positions,
                        vals,
                        left=cumulative,
                        height=0.62,
                        color=color,
                        edgecolor="white",
                        label=truncate_label(str(sec_name), 18),
                    )
                    for pos_i, val in enumerate(vals):
                        if val >= 9.0:
                            ax.text(
                                cumulative[pos_i] + val / 2.0,
                                positions[pos_i],
                                f"{val:.0f}%",
                                ha="center",
                                va="center",
                                fontsize=7.5,
                                color="#0f172a",
                            )
                else:
                    ax.bar(
                        positions,
                        vals,
                        bottom=cumulative,
                        width=0.62,
                        color=color,
                        edgecolor="white",
                        label=truncate_label(str(sec_name), 18),
                    )
                    for pos_i, val in enumerate(vals):
                        if val >= 9.0:
                            ax.text(
                                positions[pos_i],
                                cumulative[pos_i] + val / 2.0,
                                f"{val:.0f}%",
                                ha="center",
                                va="center",
                                fontsize=7.5,
                                color="#0f172a",
                            )
                cumulative += vals

            primary_labels = [str(lbl) for lbl in pct_table.index]
            if horizontal:
                ax.set_yticks(positions)
                ax.set_yticklabels(primary_labels)
                ax.invert_yaxis()
                ax.set_xlim(0, 100)
                style_axis(
                    ax,
                    title=f"{left_label} vs {right_label} — 100% Stacked Bar Plot",
                    xlabel="Percentage (%)",
                    ylabel=left_label,
                    grid_axis="x",
                )
            else:
                ax.set_xticks(positions)
                ax.set_xticklabels(
                    primary_labels,
                    rotation=15 if any(len(lbl) > 8 for lbl in primary_labels) else 0,
                )
                ax.set_ylim(0, 100)
                style_axis(
                    ax,
                    title=f"{left_label} vs {right_label} — 100% Stacked Bar Plot",
                    xlabel=left_label,
                    ylabel="Percentage (%)",
                    grid_axis="y",
                )

            ax.legend(
                title=truncate_label(right_label, 20),
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
                frameon=False,
                fontsize=8.5,
            )
        except Exception:
            close_figures([fig])
            raise
    return fig


def plot_relationships(
    df: pd.DataFrame,
    plan: PlotPlan,
    *,
    palette: str = DEFAULT_PALETTE,
    sample_size: int | None = DEFAULT_RELATIONSHIP_SAMPLE_SIZE,
) -> list[Figure]:
    """Generate two-column relationship Figures strictly following ``plan.plot_kinds``.

    Does not call ``plt.show()``; the caller displays and closes returned figures.
    """
    if plan.combination not in (
        "numerical_numerical",
        "numerical_categorical",
        "categorical_categorical",
    ):
        raise ConfigurationError(
            f"plot_relationships requires a two-column PlotPlan, got {plan.combination!r}."
        )
    if not plan.plot_kinds:
        return []

    sampled_df, _ = sample_dataframe(df, sample_size=sample_size)
    left_col, right_col = plan.columns[0], plan.columns[1]
    left_series = sampled_df.iloc[:, left_col.ref.position]
    right_series = sampled_df.iloc[:, right_col.ref.position]

    figures: list[Figure] = []
    try:
        if plan.combination == "numerical_numerical":
            x, y = extract_paired_finite_numeric(left_series, right_series)
            if x.size < 2:
                return []
            for kind in plan.plot_kinds:
                if kind == "scatter":
                    figures.append(
                        plot_scatter(
                            x,
                            y,
                            xlabel=left_col.ref.display_name,
                            ylabel=right_col.ref.display_name,
                            palette=palette,
                        )
                    )
                elif kind == "regression":
                    fig = plot_regression(
                        x,
                        y,
                        xlabel=left_col.ref.display_name,
                        ylabel=right_col.ref.display_name,
                        palette=palette,
                    )
                    if fig is not None:
                        figures.append(fig)
                else:
                    raise ConfigurationError(f"Unsupported num-num plot kind {kind!r}.")

        elif plan.combination == "numerical_categorical":
            # plot_selector normalizes columns[0] as numerical and columns[1] as categorical
            frame, ordered_labels = _prepare_num_cat_frame(left_series, right_series)
            if frame.empty or len(ordered_labels) < 2:
                return []
            for kind in plan.plot_kinds:
                if kind == "box":
                    fig = plot_grouped_box(
                        frame,
                        ordered_labels,
                        num_label=left_col.ref.display_name,
                        cat_label=right_col.ref.display_name,
                        palette=palette,
                    )
                elif kind == "violin":
                    fig = plot_grouped_violin(
                        frame,
                        ordered_labels,
                        num_label=left_col.ref.display_name,
                        cat_label=right_col.ref.display_name,
                        palette=palette,
                    )
                elif kind == "summary_bar":
                    fig = plot_summary_bar(
                        frame,
                        ordered_labels,
                        num_label=left_col.ref.display_name,
                        cat_label=right_col.ref.display_name,
                        palette=palette,
                    )
                else:
                    raise ConfigurationError(f"Unsupported num-cat plot kind {kind!r}.")
                if fig is not None:
                    figures.append(fig)

        else:
            crosstab = _prepare_crosstab(left_series, right_series)
            if crosstab.empty:
                return []
            for kind in plan.plot_kinds:
                if kind == "grouped_bar":
                    fig = plot_grouped_bar(
                        crosstab,
                        left_label=left_col.ref.display_name,
                        right_label=right_col.ref.display_name,
                        palette=palette,
                    )
                elif kind == "stacked_bar":
                    fig = plot_stacked_bar(
                        crosstab,
                        left_label=left_col.ref.display_name,
                        right_label=right_col.ref.display_name,
                        palette=palette,
                    )
                else:
                    raise ConfigurationError(f"Unsupported cat-cat plot kind {kind!r}.")
                if fig is not None:
                    figures.append(fig)
    except Exception:
        close_figures(figures)
        raise

    return figures
