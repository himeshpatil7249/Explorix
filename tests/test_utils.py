"""Tests for retained utility helpers: logging and label formatting."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from explorix.utils.formatting import safe_display_name, truncate_label
from explorix.utils.logging import PACKAGE_LOGGER_NAME, get_logger


def test_get_logger_uses_package_hierarchy_and_null_handler() -> None:
    pkg_logger = get_logger()
    assert pkg_logger.name == PACKAGE_LOGGER_NAME
    assert any(isinstance(h, logging.NullHandler) for h in pkg_logger.handlers)

    child = get_logger("api")
    assert child.name == "explorix.api"

    prefixed = get_logger("explorix.plotting")
    assert prefixed.name == "explorix.plotting"


def test_formatting_helpers() -> None:
    assert safe_display_name(None) == "<None>"
    assert safe_display_name(pd.NA) == "<NA>"
    assert safe_display_name(np.nan) == "<NA>"
    assert safe_display_name("") == "<empty>"
    assert safe_display_name(42) == "42"
    assert safe_display_name(("group", "metric")) == "('group', 'metric')"

    assert truncate_label("short", 10) == "short"
    assert truncate_label("abcdefghijk", 8) == "abcde..."
    with pytest.raises(ValueError):
        truncate_label("abc", 3)
