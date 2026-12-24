"""Environment compatibility smoke tests for Pandas 3.x, NumPy 2.x, Matplotlib, and Seaborn."""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def test_runtime_stack_compatibility_with_pandas_3_dtypes() -> None:
    df = pd.DataFrame(
        {
            "num": pd.Series([1.0, 2.5, 3.0, np.nan, 4.5], dtype="Float64"),
            "cat": pd.Series(["alpha", "beta", "alpha", "gamma", None], dtype="string"),
            "flag": pd.Series([True, False, True, True, pd.NA], dtype="boolean"),
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    try:
        sns.histplot(x=df["num"].dropna().to_numpy(dtype=float), ax=axes[0])
        sns.countplot(x=df["cat"].dropna().astype(str), ax=axes[1])
    finally:
        plt.close(fig)

    assert plt.get_fignums() == []
