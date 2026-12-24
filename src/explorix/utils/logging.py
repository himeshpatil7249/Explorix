"""Logging setup for Explorix."""

from __future__ import annotations

import logging

PACKAGE_LOGGER_NAME = "explorix"

_package_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
if not any(isinstance(handler, logging.NullHandler) for handler in _package_logger.handlers):
    _package_logger.addHandler(logging.NullHandler())


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a package-scoped logger without mutating global logging configuration."""
    if not name or name == PACKAGE_LOGGER_NAME:
        return logging.getLogger(PACKAGE_LOGGER_NAME)
    if name.startswith(f"{PACKAGE_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{PACKAGE_LOGGER_NAME}.{name}")
