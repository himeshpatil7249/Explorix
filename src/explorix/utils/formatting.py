"""Focused display and label-formatting helpers."""

from __future__ import annotations

from typing import Any

import pandas as pd


def safe_display_name(label: Any) -> str:
    """Convert any column or category label to a clean display string."""
    if label is None:
        return "<None>"
    if isinstance(label, (list, tuple, dict, set)):
        return str(label)
    try:
        if pd.api.types.is_scalar(label) and bool(pd.isna(label)):
            return "<NA>"
    except (TypeError, ValueError):
        pass
    text = str(label)
    return text if text != "" else "<empty>"


def truncate_label(text: str, max_length: int = 40) -> str:
    """Truncate long labels cleanly with an ellipsis."""
    if max_length < 4:
        raise ValueError(f"max_length must be >= 4, got {max_length}.")
    if len(text) <= max_length:
        return text
    return f"{text[: max_length - 3]}..."
