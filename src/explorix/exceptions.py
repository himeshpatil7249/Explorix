"""Custom exceptions raised by Explorix."""

from __future__ import annotations


class ExplorixError(Exception):
    """Base exception for all errors raised by Explorix."""


class InvalidDataError(ExplorixError):
    """Raised when the provided dataset is not a valid or supported DataFrame."""


class EmptyDataError(InvalidDataError):
    """Raised when an operation cannot proceed because the DataFrame is empty."""


class ConfigurationError(ExplorixError):
    """Raised when selected columns, types, or options are invalid."""


class ColumnNotFoundError(ExplorixError):
    """Raised when a requested column cannot be found in the dataset."""


class AmbiguousColumnError(ExplorixError):
    """Raised when a column label matches multiple duplicate columns."""


class VisualizationError(ExplorixError):
    """Raised when configuring or generating a visualization fails."""
