"""Tests for explorix.plotting.styles."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from explorix import VisualizationError
from explorix.plotting.styles import (
    close_figures,
    create_figure,
    display_and_close_figures,
    get_palette_colors,
    style_axis,
    style_context,
)


def test_create_figure_and_style_axis_preserve_global_rcparams() -> None:
    initial_edgecolor = plt.rcParams["axes.edgecolor"]

    fig, ax, colors = create_figure(figsize=(5.5, 3.2), palette="deep")
    try:
        assert len(colors) == 6
        assert fig.get_constrained_layout() is True
        ax.plot([1, 2, 3], [2, 4, 6], color=colors[0])
        style_axis(ax, title="Sample Title", xlabel="X Axis", ylabel="Y Axis", integer_ticks="y")
        assert ax.get_title() == "Sample Title"
        assert ax.title.get_fontweight() == "bold"
        fig.canvas.draw()
        assert all(float(tick).is_integer() for tick in ax.get_yticks())
        assert plt.get_fignums() == [fig.number]
    finally:
        close_figures([fig])

    assert plt.get_fignums() == []
    assert plt.rcParams["axes.edgecolor"] == initial_edgecolor


def test_display_and_close_figures_calls_show_once_and_always_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    show_calls = 0

    def _fake_show() -> None:
        nonlocal show_calls
        show_calls += 1

    monkeypatch.setattr(plt, "show", _fake_show)

    fig1, _, _ = create_figure()
    fig2, _, _ = create_figure()
    assert len(plt.get_fignums()) == 2

    display_and_close_figures([fig1, fig2])
    assert show_calls == 1
    assert plt.get_fignums() == []

    # Empty list should not invoke plt.show()
    display_and_close_figures([])
    assert show_calls == 1


def test_display_and_close_figures_closes_even_if_show_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _failing_show() -> None:
        raise RuntimeError("display backend failure")

    monkeypatch.setattr(plt, "show", _failing_show)

    fig1, _, _ = create_figure()
    fig2, _, _ = create_figure()
    assert len(plt.get_fignums()) == 2

    with pytest.raises(RuntimeError, match="display backend failure"):
        display_and_close_figures([fig1, fig2])

    assert plt.get_fignums() == []


def test_invalid_palette_raises_visualization_error() -> None:
    with pytest.raises(VisualizationError):
        get_palette_colors("nonexistent_palette_name_xyz")

    with pytest.raises(VisualizationError), style_context("nonexistent_palette_name_xyz"):
        pass

    fig, ax, _ = create_figure()
    try:
        with pytest.raises(VisualizationError):
            style_axis(ax, integer_ticks="z")  # type: ignore[arg-type]
    finally:
        close_figures([fig])
