"""Single-column categorical plotting functions (Count, Top-K Bar, Pie chart)."""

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
from explorix.plotting.data_prep import (
    disambiguate_category_labels,
    extract_non_null_value_counts,
    truncate_unique_labels,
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

_FULL_SORT_MAX_UNIQUE = 5_000
_MAX_TICK_LABEL_LEN = 26
_DEFAULT_MAX_CHART_CATEGORIES = 15
_DEFAULT_PIE_MAX_CATEGORIES = 5


def _prepare_category_bars(
    series: pd.Series,
    *,
    max_categories: int,
    include_other: bool,
) -> tuple[list[str], list[int], list[float], int, int, bool]:
    """Compute sorted category labels, counts, percentages, and optional Other bucket."""
    vc, _ = extract_non_null_value_counts(series)
    if vc.empty:
        return [], [], [], 0, 0, False

    total_count = int(vc.sum())
    unique_count = int(vc.size)

    if unique_count <= _FULL_SORT_MAX_UNIQUE:
        raw_items = [(idx, int(cnt)) for idx, cnt in vc.items()]
        labeled_all, _ = disambiguate_category_labels(raw_items)
        sorted_desc = sorted(labeled_all, key=lambda item: (-item[2], item[0], item[1]))
        selected = sorted_desc[:max_categories]
    else:
        top_slice = [(idx, int(cnt)) for idx, cnt in vc.iloc[:max_categories].items()]
        labeled_top, _ = disambiguate_category_labels(top_slice)
        selected = sorted(labeled_top, key=lambda item: (-item[2], item[0], item[1]))

    labels, used_labels = truncate_unique_labels(
        [label for label, _, _ in selected],
        max_length=_MAX_TICK_LABEL_LEN,
    )
    counts = [cnt for _, _, cnt in selected]
    percentages = [(cnt / total_count) * 100.0 for cnt in counts]

    displayed_total = sum(counts)
    tail_count = total_count - displayed_total
    has_other = False
    if include_other and tail_count > 0:
        remaining = max(0, unique_count - len(selected))
        other_label = f"Other ({remaining:,})" if remaining > 0 else "Other"
        other_short = truncate_label(other_label, _MAX_TICK_LABEL_LEN)
        suffix = 1
        while other_short in used_labels:
            tag = f"#{suffix}"
            prefix_limit = max(1, _MAX_TICK_LABEL_LEN - len(tag))
            other_short = f"{truncate_label(other_label, prefix_limit)}{tag}"
            suffix += 1
        labels.append(other_short)
        counts.append(tail_count)
        percentages.append((tail_count / total_count) * 100.0)
        has_other = True

    return labels, counts, percentages, total_count, unique_count, has_other


def _render_bar_figure(
    labels: list[str],
    counts: list[int],
    percentages: list[float],
    *,
    title: str,
    horizontal: bool,
    has_other: bool,
    palette: str,
) -> Figure:
    n_bars = len(labels)
    positions = np.arange(n_bars)
    bar_colors = get_palette_colors(palette, n_colors=max(1, n_bars))
    if has_other:
        bar_colors[-1] = (0.58, 0.64, 0.72)

    figsize = (
        (7.2, max(3.2, 0.44 * n_bars + 1.2)) if horizontal else (max(5.5, 0.85 * n_bars + 1.6), 4.0)
    )

    with style_context(palette):
        fig, ax = plt.subplots(
            figsize=figsize,
            dpi=DEFAULT_DPI,
            facecolor="white",
            layout="constrained",
        )
        try:
            if horizontal:
                sns.barplot(
                    x=counts,
                    y=positions,
                    hue=positions,
                    palette=bar_colors[:n_bars],
                    orient="h",
                    legend=False,
                    ax=ax,
                )
                ax.set_yticks(positions)
                ax.set_yticklabels(labels)
                max_count = max(counts) if counts else 1
                ax.set_xlim(0, max_count * 1.18)
                for pos, cnt, pct in zip(positions, counts, percentages, strict=True):
                    ax.text(
                        cnt + max_count * 0.015,
                        pos,
                        f"{cnt:,} ({pct:.1f}%)",
                        va="center",
                        fontsize=8,
                        color="#334155",
                    )
                style_axis(
                    ax,
                    title=title,
                    xlabel="Count",
                    grid_axis="x",
                    integer_ticks="x",
                )
            else:
                sns.barplot(
                    x=positions,
                    y=counts,
                    hue=positions,
                    palette=bar_colors[:n_bars],
                    legend=False,
                    ax=ax,
                )
                ax.set_xticks(positions)
                ax.set_xticklabels(
                    labels,
                    rotation=15 if any(len(lbl) > 8 for lbl in labels) else 0,
                )
                max_count = max(counts) if counts else 1
                ax.set_ylim(0, max_count * 1.16)
                for pos, cnt, pct in zip(positions, counts, percentages, strict=True):
                    ax.text(
                        pos,
                        cnt + max_count * 0.02,
                        f"{cnt:,}\n({pct:.1f}%)",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        color="#334155",
                    )
                style_axis(
                    ax,
                    title=title,
                    ylabel="Count",
                    grid_axis="y",
                    integer_ticks="y",
                )
        except Exception:
            close_figures([fig])
            raise
    return fig


def plot_count(
    series: pd.Series,
    *,
    label: str,
    max_categories: int = _DEFAULT_MAX_CHART_CATEGORIES,
    palette: str = DEFAULT_PALETTE,
) -> Figure | None:
    """Create and return a Count plot Figure (vertical or horizontal automatically)."""
    labels, counts, percentages, _, unique_count, has_other = _prepare_category_bars(
        series,
        max_categories=max_categories,
        include_other=True,
    )
    if unique_count < 2:
        return None

    use_horizontal = unique_count > 6 or len(labels) > 6 or any(len(lbl) > 12 for lbl in labels)
    return _render_bar_figure(
        labels,
        counts,
        percentages,
        title=f"{label} — Category Counts",
        horizontal=use_horizontal,
        has_other=has_other,
        palette=palette,
    )


def plot_bar(
    series: pd.Series,
    *,
    label: str,
    max_categories: int = _DEFAULT_MAX_CHART_CATEGORIES,
    palette: str = DEFAULT_PALETTE,
) -> Figure | None:
    """Create and return a horizontal Top-K Bar plot Figure with an aggregated Other bar."""
    labels, counts, percentages, _, unique_count, has_other = _prepare_category_bars(
        series,
        max_categories=max_categories,
        include_other=True,
    )
    if unique_count < 2:
        return None

    return _render_bar_figure(
        labels,
        counts,
        percentages,
        title=f"{label} — Top {min(unique_count, max_categories)} Categories",
        horizontal=True,
        has_other=has_other,
        palette=palette,
    )


def plot_pie(
    series: pd.Series,
    *,
    label: str,
    pie_max_categories: int = _DEFAULT_PIE_MAX_CATEGORIES,
    palette: str = DEFAULT_PALETTE,
) -> Figure | None:
    """Create and return a Pie chart Figure when category count is within limit."""
    labels, counts, _, _, unique_count, _ = _prepare_category_bars(
        series,
        max_categories=pie_max_categories,
        include_other=False,
    )
    if unique_count < 2 or unique_count > pie_max_categories:
        return None

    n_slices = len(labels)
    pie_colors = get_palette_colors(palette, n_colors=max(2, n_slices))

    with style_context(palette):
        fig, ax = plt.subplots(
            figsize=(7.0, 4.0),
            dpi=DEFAULT_DPI,
            facecolor="white",
            layout="constrained",
        )
        try:
            wedges, _, autotexts = ax.pie(
                counts,
                labels=None,
                autopct="%1.1f%%",
                startangle=90,
                colors=pie_colors[:n_slices],
                pctdistance=0.75,
                wedgeprops={"edgecolor": "white", "linewidth": 1.2},
            )
            for text in autotexts:
                text.set_fontsize(8.5)
                text.set_color("#0f172a")

            ax.legend(
                wedges,
                labels,
                title="Categories",
                loc="center left",
                bbox_to_anchor=(1.0, 0.5),
                frameon=False,
                fontsize=8.5,
            )
            ax.set_title(
                truncate_label(f"{label} — Share Breakdown", 60),
                pad=10,
                color="#0f172a",
                fontsize=11,
                fontweight="bold",
            )
            ax.set_aspect("equal")
        except Exception:
            close_figures([fig])
            raise
    return fig


def plot_categorical(
    df: pd.DataFrame,
    plan: PlotPlan,
    *,
    max_categories: int = _DEFAULT_MAX_CHART_CATEGORIES,
    pie_max_categories: int = _DEFAULT_PIE_MAX_CATEGORIES,
    palette: str = DEFAULT_PALETTE,
) -> list[Figure]:
    """Generate separate categorical Figures strictly following ``plan.plot_kinds``.

    Does not call ``plt.show()``; the caller displays and closes returned figures.
    """
    if plan.combination != "single_categorical":
        raise ConfigurationError(
            f"plot_categorical requires a 'single_categorical' PlotPlan, got {plan.combination!r}."
        )
    if not plan.plot_kinds:
        return []

    col = plan.columns[0]
    series = df.iloc[:, col.ref.position]

    figures: list[Figure] = []
    try:
        for kind in plan.plot_kinds:
            if kind == "count":
                fig = plot_count(
                    series,
                    label=col.ref.display_name,
                    max_categories=max_categories,
                    palette=palette,
                )
            elif kind == "bar":
                fig = plot_bar(
                    series,
                    label=col.ref.display_name,
                    max_categories=max_categories,
                    palette=palette,
                )
            elif kind == "pie":
                fig = plot_pie(
                    series,
                    label=col.ref.display_name,
                    pie_max_categories=pie_max_categories,
                    palette=palette,
                )
            else:
                raise ConfigurationError(f"Unsupported categorical plot kind {kind!r}.")

            if fig is not None:
                figures.append(fig)
    except Exception:
        close_figures(figures)
        raise

    return figures
