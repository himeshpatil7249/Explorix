"""Tests for Explorix custom exception hierarchy."""

from __future__ import annotations

from explorix import (
    AmbiguousColumnError,
    ColumnNotFoundError,
    ConfigurationError,
    EmptyDataError,
    ExplorixError,
    InvalidDataError,
    VisualizationError,
)


def test_exception_inheritance() -> None:
    assert issubclass(InvalidDataError, ExplorixError)
    assert issubclass(EmptyDataError, InvalidDataError)
    assert issubclass(ConfigurationError, ExplorixError)
    assert issubclass(ColumnNotFoundError, ExplorixError)
    assert issubclass(AmbiguousColumnError, ExplorixError)
    assert issubclass(VisualizationError, ExplorixError)
