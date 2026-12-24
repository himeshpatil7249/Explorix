"""Explorix — A simple, lightweight Python data visualization library."""

from __future__ import annotations

from explorix.api import visualize
from explorix.exceptions import (
    AmbiguousColumnError,
    ColumnNotFoundError,
    ConfigurationError,
    EmptyDataError,
    ExplorixError,
    InvalidDataError,
    VisualizationError,
)

__version__ = "0.1.0"

__all__ = [
    "AmbiguousColumnError",
    "ColumnNotFoundError",
    "ConfigurationError",
    "EmptyDataError",
    "ExplorixError",
    "InvalidDataError",
    "VisualizationError",
    "__version__",
    "visualize",
]
