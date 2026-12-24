"""Quickstart example demonstrating all five Explorix 1.0 visualization modes.

Run from the repository root:
    python examples/quickstart.py
"""

from __future__ import annotations

import pandas as pd

import explorix


def build_sample_dataset() -> pd.DataFrame:
    """Create a small, realistic employee dataset for visualization."""
    return pd.DataFrame(
        {
            "department": [
                "Engineering",
                "Engineering",
                "Engineering",
                "Engineering",
                "Engineering",
                "Sales",
                "Sales",
                "Sales",
                "Sales",
                "Sales",
                "Marketing",
                "Marketing",
                "Marketing",
                "Marketing",
                "HR",
                "HR",
                "HR",
                "HR",
            ],
            "role_level": [
                "Senior",
                "Senior",
                "Mid",
                "Mid",
                "Junior",
                "Senior",
                "Mid",
                "Mid",
                "Junior",
                "Junior",
                "Senior",
                "Mid",
                "Mid",
                "Junior",
                "Senior",
                "Mid",
                "Junior",
                "Junior",
            ],
            "years_experience": [
                9,
                7,
                5,
                4,
                1,
                8,
                5,
                4,
                2,
                1,
                7,
                4,
                3,
                2,
                10,
                5,
                2,
                1,
            ],
            "salary": [
                148_000,
                134_000,
                112_000,
                105_000,
                82_000,
                118_000,
                92_000,
                86_000,
                68_000,
                62_000,
                108_000,
                84_000,
                79_000,
                65_000,
                110_000,
                80_000,
                63_000,
                58_000,
            ],
        }
    )


def main() -> None:
    """Run all five column-type combinations supported by explorix.visualize()."""
    df = build_sample_dataset()

    # 1. Single numerical column -> Histogram, KDE, Box plot
    explorix.visualize(df, "salary", types="numerical")

    # 2. Single categorical column -> Count plot and Pie chart (<= 5 categories)
    explorix.visualize(df, "department", types="categorical")

    # 3. Numerical + Numerical -> Scatter plot and Regression fit
    explorix.visualize(df, "years_experience", "salary", types=("numerical", "numerical"))

    # 4. Numerical + Categorical (either column order works) -> Box, Violin, Summary Bar
    explorix.visualize(df, "department", "salary", types=("categorical", "numerical"))

    # 5. Categorical + Categorical -> Grouped Count Bar and 100% Stacked Bar
    explorix.visualize(df, "department", "role_level", types=("categorical", "categorical"))


if __name__ == "__main__":
    main()
